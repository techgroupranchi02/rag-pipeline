"""
AVT API Client — HTTP wrapper for calling the Laravel REST API.
Handles JWT auth forwarding and provides methods for each entity CRUD operation.
"""

import httpx
import logging
import json
import asyncio
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)

# Automatically handle HTTP 429 Too Many Requests in all asynchronous requests
class SafeAsyncClient(httpx.AsyncClient):
    async def request(self, *args, **kwargs):
        for attempt in range(4):
            try:
                resp = await super().request(*args, **kwargs)
                if resp.status_code == 429:
                    wait_time = (attempt + 1) * 3.0
                    logger.warning(
                        f"HTTP 429 Too Many Requests. Waiting {wait_time}s (attempt {attempt+1}/4) and retrying..."
                    )
                    await asyncio.sleep(wait_time)
                    continue
                return resp
            except Exception as e:
                if attempt == 3:
                    raise
                wait_time = (attempt + 1) * 2.0
                logger.warning(f"Request failed: {e}. Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
        return await super().request(*args, **kwargs)

httpx.AsyncClient = SafeAsyncClient

# Default Laravel API base URL
DEFAULT_API_BASE = "http://31.97.230.38:4002/api/v1"


class AVTApiClient:
    """HTTP client for calling AVT Laravel APIs with JWT auth forwarding."""

    def __init__(self, base_url: str = DEFAULT_API_BASE, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _headers(self, token: str) -> dict:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }

    def _parse_response(self, response: httpx.Response) -> Dict[str, Any]:
        """Parse API response, handling the double-JSON encoding and malformed JSON
        that the Laravel API sometimes returns from RabbitMQ."""
        import re
        raw_text = response.text
        try:
            data = response.json()
            # Laravel sometimes returns a JSON string inside a JSON response
            if isinstance(data, str):
                # Clean common malformed JSON patterns from RabbitMQ
                cleaned = data
                # Fix empty data fields like "data":} → "data":{}
                cleaned = re.sub(r'"data"\s*:\s*}', '"data":{}}', cleaned)
                # Fix trailing commas before closing braces
                cleaned = re.sub(r',\s*}', '}', cleaned)
                cleaned = re.sub(r',\s*]', ']', cleaned)
                try:
                    data = json.loads(cleaned)
                except json.JSONDecodeError:
                    # Try the original string
                    try:
                        data = json.loads(data)
                    except json.JSONDecodeError as e2:
                        logger.error(f"JSON parse failed even after cleanup: {e2}")
                        logger.error(f"Raw string: {data[:500]}")
                        # Try to extract useful info via regex
                        return self._extract_from_malformed(data, raw_text)
            return data
        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"Failed to parse response: {e}, raw: {raw_text[:500]}")
            return self._extract_from_malformed(raw_text, raw_text)

    def _extract_from_malformed(self, text: str, raw_text: str) -> Dict[str, Any]:
        """Extract useful data from malformed JSON using regex."""
        import re
        result = {"_raw": raw_text[:500]}
        
        # Try to extract status_code
        status_match = re.search(r'"status_code"\s*:\s*"([^"]+)"', text)
        if status_match:
            result["status_code"] = status_match.group(1)
        
        # Try to extract generated_id
        id_match = re.search(r'"generated_id"\s*:\s*"?(\d+)"?', text)
        if id_match:
            result["data"] = {"generated_id": id_match.group(1)}
        
        # Try to extract screen_id
        screen_match = re.search(r'"screen_id"\s*:\s*"?(\d+)"?', text)
        if screen_match:
            if "data" not in result:
                result["data"] = {}
            result["data"]["screen_id"] = screen_match.group(1)
        
        # Try to extract any *_id fields
        for id_field in ['test_action_id', 'test_case_id', 'test_suite_id', 'job_id', 'webelement_id']:
            match = re.search(f'"{id_field}"\s*:\s*"?(\d+)"?', text)
            if match:
                if "data" not in result:
                    result["data"] = {}
                result["data"][id_field] = match.group(1)
        
        if "status_code" not in result and "data" not in result:
            result["error"] = f"Malformed response: {text[:200]}"
        
        logger.info(f"Extracted from malformed JSON: {result}")
        return result

    # ─── Projects ───────────────────────────────────────────────────────

    async def create_project(self, token: str, name: str, description: str) -> Dict[str, Any]:
        """Create a new project."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/projects",
                headers=self._headers(token),
                json={"project_name": name, "project_description": description},
            )
            result = self._parse_response(resp)
            logger.info(f"create_project result: {result}")
            return result

    async def get_projects(self, token: str) -> Dict[str, Any]:
        """Get all projects for authenticated user."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                f"{self.base_url}/projects",
                headers=self._headers(token),
            )
            return self._parse_response(resp)

    async def create_screen(
        self,
        token: str,
        project_id: str,
        screen_name: str,
        screen_url: str,
        screen_description: str,
        pre_req_test_case_id: str = "",
        force_url: str = "",
    ) -> Dict[str, Any]:
        """Create a new screen under a project.
        
        NOTE: The RabbitMQ addScreen RPC returns null even on success.
        The screen IS created in the DB, but no ID is returned.
        Workaround: after creating, fetch the screen list and find the new one.
        """
        # Enforce correct force_url default based on prerequisite
        pre_req_id = str(pre_req_test_case_id or "").strip()
        if not pre_req_id or pre_req_id == "0":
            resolved_force_url = "1"
        else:
            resolved_force_url = "0" if force_url not in ("0", "1") else force_url

        import asyncio
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/projects/{project_id}/screens",
                headers=self._headers(token),
                json={
                    "project_id": project_id,
                    "screen_name": screen_name,
                    "screen_url": screen_url,
                    "screen_description": screen_description,
                    "pre_req_test_case_id": pre_req_id,
                    "force_url": resolved_force_url,
                },
            )
            logger.info(f"create_screen HTTP status: {resp.status_code}, raw: {resp.text[:200]}")
            if resp.status_code == 401:
                logger.error(f"create_screen: Unauthorized!")
                return {"error": "Unauthorized - invalid or expired token"}
            if resp.status_code >= 400:
                logger.error(f"create_screen: HTTP {resp.status_code}, raw: {resp.text[:300]}")
                return {"error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
            
            result = self._parse_response(resp)
            logger.info(f"create_screen parsed: {result}")
            
            # Try to extract screen_id from the response first
            screen_id = self.extract_id(result, "screen_id")
            if not screen_id:
                screen_id = self.extract_id(result, "generated_id")
            
            if screen_id:
                logger.info(f"create_screen: got screen_id={screen_id} from response")
                return {"status_code": "SUCCESS", "data": {"generated_id": screen_id, "screen_id": screen_id}}
            
            # RabbitMQ returned null — screen was created but no ID returned.
            # Wait a moment for DB commit, then fetch the screen list to find it.
            logger.info(f"create_screen: null response, polling screen list to find '{screen_name}'...")
            await asyncio.sleep(2)
            
            screens_result = await self.get_screens(token, project_id)
            screens = self._extract_screen_list(screens_result)
            
            # Find the screen we just created (match by name and url)
            for screen in reversed(screens):  # reversed = newest first (highest ID)
                if (screen.get("screen_name") == screen_name and 
                    screen.get("screen_url") == screen_url):
                    found_id = screen.get("screen_id")
                    logger.info(f"create_screen: found new screen via polling, id={found_id}")
                    return {"status_code": "SUCCESS", "data": {"generated_id": found_id, "screen_id": found_id}}
            
            # Fallback: just pick the screen with the highest ID (most recently created)
            if screens:
                newest = max(screens, key=lambda s: int(s.get("screen_id", 0)))
                found_id = newest.get("screen_id")
                logger.info(f"create_screen: using newest screen as fallback, id={found_id}")
                return {"status_code": "SUCCESS", "data": {"generated_id": found_id, "screen_id": found_id}}
            
            logger.error("create_screen: could not find created screen")
            return {"error": "Screen was created but could not determine screen_id"}

    def _extract_screen_list(self, screens_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract screen list from getScreenByProjectId response."""
        try:
            if isinstance(screens_result, dict):
                data = screens_result.get("data", {})
                if isinstance(data, dict):
                    row_data = data.get("row_data", [])
                    if isinstance(row_data, list):
                        return row_data
            if isinstance(screens_result, list):
                return screens_result
        except Exception as e:
            logger.error(f"_extract_screen_list error: {e}")
        return []

    async def get_screens(self, token: str, project_id: str) -> Dict[str, Any]:
        """Get all screens for a project."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                f"{self.base_url}/projects/{project_id}/screens",
                headers=self._headers(token),
            )
            return self._parse_response(resp)

    # ─── Web Element Tracker (Scan) ─────────────────────────────────────

    async def scan_elements(
        self, token: str, project_id: str, screen_id: str, tag: str
    ) -> Dict[str, Any]:
        """Trigger element tracker to scan a screen URL for elements of a given tag.
        
        Returns the Element Tracker response which has structure:
        {"response": {"status": {...}, "webElementList": [...]}}
        """
        async with httpx.AsyncClient(timeout=120.0) as client:  # longer timeout for scanning
            resp = await client.post(
                f"{self.base_url}/projects/{project_id}/screens/{screen_id}/web_element_tracker",
                headers=self._headers(token),
                json={"tag": tag},
            )
            result = self._parse_response(resp)
            
            # Log the response structure for debugging
            if isinstance(result, dict):
                response_obj = result.get("response", {})
                if isinstance(response_obj, dict):
                    status = response_obj.get("status", {})
                    web_list = response_obj.get("webElementList", [])
                    logger.info(f"scan_elements ({tag}): status={status}, elements={len(web_list) if isinstance(web_list, list) else 'N/A'}")
                else:
                    logger.info(f"scan_elements ({tag}): response keys={list(result.keys())}")
            else:
                logger.info(f"scan_elements ({tag}): result type={type(result).__name__}")
            
            return result


    # ─── Web Elements ───────────────────────────────────────────────────

    async def create_web_element(
        self,
        token: str,
        project_id: str,
        screen_id: str,
        webelement_name: str,
        selector_type: str,
        selector_value: str,
        tag: str,
        screenshot: str = "",
    ) -> Dict[str, Any]:
        """Create a web element under a screen."""
        payload = {
            "webelement_name": webelement_name,
            "selector_type": selector_type,
            "selector_value": selector_value,
            "tag": tag,
        }
        if screenshot:
            payload["screenshot"] = screenshot

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/projects/{project_id}/screens/{screen_id}/web_elements",
                headers=self._headers(token),
                json=payload,
            )
            result = self._parse_response(resp)
            logger.info(f"create_web_element result: {result}")
            return result

    async def get_web_elements(
        self, token: str, project_id: str, screen_id: str
    ) -> List[Dict[str, Any]]:
        """Get all web elements for a screen (includes test_actions).
        
        The Laravel getElementByScreenId returns response()->json($resultArray)
        where $resultArray is a PHP array, so the HTTP response is a proper JSON array.
        """
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                f"{self.base_url}/projects/{project_id}/screens/{screen_id}/web_elements",
                headers=self._headers(token),
            )
            try:
                data = resp.json()
                logger.info(f"get_web_elements raw type={type(data).__name__}, status={resp.status_code}")
                
                # Handle double-encoded JSON string
                if isinstance(data, str):
                    data = json.loads(data)
                
                # Direct array response (from getElementByScreenId)
                if isinstance(data, list):
                    logger.info(f"get_web_elements: got {len(data)} elements (list)")
                    return data
                
                # Dict response: check for row_data pattern
                if isinstance(data, dict):
                    # {"status_code": "SUCCESS", "data": {"row_data": [...]}}
                    if "data" in data and isinstance(data["data"], dict):
                        row_data = data["data"].get("row_data", [])
                        if isinstance(row_data, list):
                            logger.info(f"get_web_elements: got {len(row_data)} elements (row_data)")
                            return row_data
                    
                    # {"error": "..."}
                    if "error" in data:
                        logger.error(f"get_web_elements error response: {data['error']}")
                        return []
                
                logger.warning(f"get_web_elements unexpected format: {str(data)[:300]}")
                return []
            except Exception as e:
                logger.error(f"get_web_elements error: {e}, raw: {resp.text[:300]}")
                return []


    # ─── Test Actions ───────────────────────────────────────────────────

    async def create_test_action(
        self,
        token: str,
        project_id: str,
        screen_id: str,
        webelement_id: str,
        action_name: str,
        action_group_name: str,
        test_action_name: str,
        test_action_value: str = "",
    ) -> Dict[str, Any]:
        """Create a test action for a web element."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/projects/{project_id}/screens/{screen_id}/web_elements/{webelement_id}/test_actions",
                headers=self._headers(token),
                json={
                    "action_name": action_name,
                    "action_group_name": action_group_name,
                    "test_action_name": test_action_name,
                    "test_action_value": test_action_value,
                    "webelement_id": webelement_id,
                },
            )
            result = self._parse_response(resp)
            logger.info(f"create_test_action result: {result}")
            return result

    async def update_test_action_value(
        self,
        token: str,
        project_id: str,
        screen_id: str,
        webelement_id: str,
        test_action_id: str,
        test_action_name: str,
        test_action_value: str,
    ) -> Dict[str, Any]:
        """Update the test_action_value of an existing test action."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.put(
                f"{self.base_url}/projects/{project_id}/screens/{screen_id}/web_elements/{webelement_id}/test_actions/{test_action_id}",
                headers=self._headers(token),
                json={
                    "test_action_name": test_action_name,
                    "test_action_value": test_action_value,
                    "webelement_id": webelement_id,
                },
            )
            result = self._parse_response(resp)
            logger.info(f"update_test_action_value result: {result}")
            return result


    # ─── Test Cases ─────────────────────────────────────────────────────

    async def create_test_case(
        self,
        token: str,
        project_id: str,
        screen_id: str,
        test_case_name: str,
        test_case_url: str = "",
    ) -> Dict[str, Any]:
        """Create a test case under a screen."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/projects/{project_id}/screens/{screen_id}/test_cases",
                headers=self._headers(token),
                json={
                    "test_case_name": test_case_name,
                    "test_case_url": test_case_url,
                    "screen_id": screen_id,
                },
            )
            result = self._parse_response(resp)
            logger.info(f"create_test_case result: {result}")
            return result

    async def add_actions_to_test_case(
        self,
        token: str,
        project_id: str,
        screen_id: str,
        test_case_id: str,
        test_action_ids: str,
        order_list: str,
        update_type: str = "add",
        is_test_case: str = "0",
    ) -> Dict[str, Any]:
        """Add test actions to a test case."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/projects/{project_id}/screens/{screen_id}/test_cases/{test_case_id}/test_actions",
                headers=self._headers(token),
                json={
                    "test_action_ids": test_action_ids,
                    "order_list": order_list,
                    "update_type": update_type,
                    "is_test_case": is_test_case,
                    "screen_id": screen_id,
                },
            )
            result = self._parse_response(resp)
            logger.info(f"add_actions_to_test_case result: {result}")
            return result

    async def get_test_cases(
        self, token: str, project_id: str, screen_id: str
    ) -> Dict[str, Any]:
        """Get all test cases for a screen."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                f"{self.base_url}/projects/{project_id}/screens/{screen_id}/test_cases",
                headers=self._headers(token),
            )
            return self._parse_response(resp)

    # ─── Test Suites ────────────────────────────────────────────────────

    async def create_test_suite(
        self,
        token: str,
        project_id: str,
        test_suite_name: str,
        test_suite_type: str = "SEQUENTIAL",
    ) -> Dict[str, Any]:
        """Create a test suite under a project."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/projects/{project_id}/test_suites",
                headers=self._headers(token),
                json={
                    "project_id": project_id,
                    "test_suite_name": test_suite_name,
                    "test_suite_type": test_suite_type,
                },
            )
            result = self._parse_response(resp)
            logger.info(f"create_test_suite result: {result}")

            # Check if we got a suite ID back
            suite_id = self.extract_id(result, "test_suite_id")
            if suite_id:
                return result

            # RabbitMQ RPC returned empty data — poll to find the suite by name
            logger.warning("create_test_suite returned no ID, polling for suite by name...")
            import asyncio
            for attempt in range(5):
                await asyncio.sleep(1.5)
                try:
                    list_resp = await client.get(
                        f"{self.base_url}/projects/{project_id}/test_suites",
                        headers=self._headers(token),
                    )
                    list_result = self._parse_response(list_resp)
                    suites = []
                    if isinstance(list_result, dict):
                        suites = list_result.get("data", {}).get("row_data", [])
                    elif isinstance(list_result, list):
                        suites = list_result

                    # Find the suite matching our name
                    for suite in reversed(suites):  # reversed = newest first
                        if suite.get("test_suite_name") == test_suite_name:
                            found_id = str(suite.get("test_suite_id", ""))
                            if found_id:
                                logger.info(f"Found test_suite_id={found_id} by polling (attempt {attempt+1})")
                                result["data"] = {"row_data": [suite]}
                                return result
                except Exception as e:
                    logger.warning(f"Poll attempt {attempt+1} failed: {e}")

            logger.error(f"Failed to find test_suite_id after 5 poll attempts for '{test_suite_name}'")
            return result

    async def add_test_cases_to_suite(
        self,
        token: str,
        project_id: str,
        test_suite_id: str,
        test_case_ids: str,
        order_list: str,
        screen_id: str,
        update_type: str = "add_test_case",
    ) -> Dict[str, Any]:
        """Add test cases to a test suite."""
        # Ensure screen_id has the same number of comma-separated items as test_case_ids
        num_cases = len(test_case_ids.split(','))
        num_screens = len(screen_id.split(','))
        if num_screens == 1 and num_cases > 1:
            screen_id = ",".join([screen_id] * num_cases)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/projects/{project_id}/test_suites/{test_suite_id}/test_cases",
                headers=self._headers(token),
                json={
                    "test_case_ids": test_case_ids,
                    "order_list": order_list,
                    "update_type": update_type,
                    "screen_id": screen_id,
                    "project_id": project_id,
                },
            )
            result = self._parse_response(resp)
            logger.info(f"add_test_cases_to_suite result: {result}")
            return result

    # ─── Jobs ───────────────────────────────────────────────────────────

    async def create_job(
        self,
        token: str,
        project_id: str,
        job_name: str,
        test_suite_id: int,
        browser: str = "chrome",
        cron_format: str = "0 0 9 * * ?",
        is_enabled: bool = True,
    ) -> Dict[str, Any]:
        """Create a scheduled job for a test suite."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/projects/{project_id}/jobs",
                headers=self._headers(token),
                json={
                    "job_name": job_name,
                    "cron_format": cron_format,
                    "is_enabled": 1 if is_enabled else 0,
                    "test_suite_id": test_suite_id,
                    "browser": browser,
                    "project_id": project_id,
                },
            )
            result = self._parse_response(resp)
            logger.info(f"create_job result: {result}")

            # Check if we got a job ID back
            job_id = self.extract_id(result, "job_id")
            if job_id:
                return result

            # RabbitMQ RPC returned empty data — poll to find the job by name
            logger.warning("create_job returned no ID, polling for job by name...")
            import asyncio
            for attempt in range(5):
                await asyncio.sleep(1.5)
                try:
                    list_resp = await client.get(
                        f"{self.base_url}/projects/{project_id}/jobs",
                        headers=self._headers(token),
                    )
                    list_result = self._parse_response(list_resp)
                    jobs = []
                    if isinstance(list_result, dict):
                        jobs = list_result.get("data", {}).get("row_data", [])
                    elif isinstance(list_result, list):
                        jobs = list_result

                    # Find the job matching our name
                    for job in reversed(jobs):  # reversed = newest first
                        if job.get("job_name") == job_name:
                            found_id = str(job.get("job_id", ""))
                            if found_id:
                                logger.info(f"Found job_id={found_id} by polling (attempt {attempt+1})")
                                result["data"] = {"row_data": [job]}
                                return result
                except Exception as e:
                    logger.warning(f"Poll attempt {attempt+1} failed: {e}")

            logger.error(f"Failed to find job_id after 5 poll attempts for '{job_name}'")
            return result

    # ─── Job Results ────────────────────────────────────────────────────

    async def get_job_results(
        self, token: str, project_id: str
    ) -> Dict[str, Any]:
        """Get job results for a project."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                f"{self.base_url}/projects/{project_id}/job_results",
                headers=self._headers(token),
            )
            return self._parse_response(resp)

    # ─── Action Groups (for mapping element tags to actions) ────────────

    async def get_action_groups(self, token: str) -> Dict[str, Any]:
        """Get all action groups."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                f"{self.base_url}/testGroups",
                headers=self._headers(token),
            )
            return self._parse_response(resp)

    async def get_actions_by_group(
        self, token: str, group_id: str
    ) -> Dict[str, Any]:
        """Get actions for a specific action group."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                f"{self.base_url}/testGroups/{group_id}/actions",
                headers=self._headers(token),
            )
            return self._parse_response(resp)

    async def get_groups_by_tag(
        self, token: str, tag: str
    ) -> Dict[str, Any]:
        """Get action groups filtered by tag."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                f"{self.base_url}/testGroups/{tag}/groups",
                headers=self._headers(token),
            )
            return self._parse_response(resp)

    async def create_action_group(
        self, token: str, action_group_name: str, tag: str = "ALL"
    ) -> Dict[str, Any]:
        """Create a new action group."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/testGroups",
                headers=self._headers(token),
                json={
                    "action_group_name": action_group_name,
                    "tag": tag,
                },
            )
            result = self._parse_response(resp)
            logger.info(f"create_action_group result: {result}")
            return result

    async def create_action(
        self, token: str, group_id: str, action_name: str,
        is_value_required: int = 0,
    ) -> Dict[str, Any]:
        """Create a new action under an action group."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/testGroups/{group_id}/actions",
                headers=self._headers(token),
                json={
                    "action_name": action_name,
                    "is_value_required": is_value_required,
                },
            )
            result = self._parse_response(resp)
            logger.info(f"create_action result: {result}")
            return result

    # ─── Utility ────────────────────────────────────────────────────────

    def extract_id(self, result: Dict[str, Any], id_field: str) -> Optional[str]:
        """Extract an ID from a typical AVT API response.
        
        The response structure is usually:
        {"status_code": "SUCCESS", "data": {"row_data": [{"field": "value", ...}]}}
        or {"status_code": "SUCCESS", "data": {"generated_id": "123"}}
        """
        import re
        try:
            if isinstance(result, str):
                result = json.loads(result)

            # Direct ID in data
            if "data" in result:
                data = result["data"]
                if isinstance(data, dict):
                    # Check row_data array
                    if "row_data" in data and isinstance(data["row_data"], list):
                        for row in data["row_data"]:
                            if id_field in row:
                                return str(row[id_field])
                    # Direct field in data
                    if id_field in data:
                        return str(data[id_field])
                    # Check generated_id as universal fallback
                    if "generated_id" in data:
                        return str(data["generated_id"])
            
            # Check top level
            if id_field in result:
                return str(result[id_field])

            # Regex fallback on raw text if available
            raw = result.get("_raw", "")
            if raw:
                # Try the specific id_field
                match = re.search(f'"{id_field}"\s*:\s*"?(\d+)"?', raw)
                if match:
                    return match.group(1)
                # Try generated_id
                match = re.search(r'"generated_id"\s*:\s*"?(\d+)"?', raw)
                if match:
                    return match.group(1)

            logger.warning(f"Could not extract {id_field} from result: {json.dumps(result)[:300]}")
            return None
        except Exception as e:
            logger.error(f"extract_id error: {e}")
            return None
