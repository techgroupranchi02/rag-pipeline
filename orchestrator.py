"""
AVT Automation Orchestrator — Core pipeline that chains API calls to go from
URL → Screen → Elements → Actions → Test Cases → Suite → Job → Execute.

Updated to validate AI-generated actions against the DB and auto-create
any missing action groups or actions before saving test actions.
"""

import asyncio
import logging
import json
from typing import Dict, Any, List, Optional
from datetime import datetime

from api_client import AVTApiClient
from ai_engine import AIEngine, ACTION_GROUPS_DB, ACTIONS_DB

logger = logging.getLogger(__name__)

# All HTML tags to scan
ALL_TAGS = ["input", "button", "a", "select", "textarea"]


class AutomationOrchestrator:
    """Orchestrates the full URL-to-test pipeline."""

    def __init__(self, api_client: AVTApiClient, ai_engine: AIEngine):
        self.api = api_client
        self.ai = ai_engine
        # Cached action registry from DB (loaded once per pipeline run)
        self._action_groups_cache: Optional[Dict[str, Dict]] = None
        self._actions_cache: Optional[Dict[str, Dict]] = None

    # ─── Action Registry ────────────────────────────────────────────────

    async def _load_action_registry(self, token: str) -> None:
        """Load all action groups and their actions from the DB API and cache them."""
        try:
            # Fetch all action groups
            groups_result = await self.api.get_action_groups(token)
            groups_list = self._extract_row_data(groups_result)

            self._action_groups_cache = {}
            for g in groups_list:
                name = g.get("action_group_name", "")
                if name:
                    self._action_groups_cache[name] = g

            logger.info(
                "Loaded %d action groups from DB: %s",
                len(self._action_groups_cache),
                list(self._action_groups_cache.keys()),
            )

            # Fetch actions for each group
            self._actions_cache = {}
            for name, group_data in self._action_groups_cache.items():
                gid = group_data.get("action_group_id")
                if not gid:
                    continue
                try:
                    actions_result = await self.api.get_actions_by_group(token, str(gid))
                    actions_list = self._extract_row_data(actions_result)
                    for a in actions_list:
                        aname = a.get("action_name", "")
                        if aname:
                            # Normalize: actions from API have spaces (underscores replaced),
                            # but DB stores them with underscores
                            normalized = aname.replace(" ", "_")
                            self._actions_cache[normalized] = {
                                **a,
                                "action_name": normalized,
                                "action_group_name": name,
                            }
                except Exception as e:
                    logger.warning("Failed to load actions for group %s: %s", name, e)

            logger.info("Loaded %d actions from DB", len(self._actions_cache))

        except Exception as e:
            logger.error("Failed to load action registry from DB: %s", e)
            # Fall back to static data from ai_engine module
            self._action_groups_cache = {
                g["action_group_name"]: g for g in ACTION_GROUPS_DB
            }
            self._actions_cache = {}
            for a in ACTIONS_DB:
                gid = a["action_group_id"]
                group = next(
                    (g for g in ACTION_GROUPS_DB if g["action_group_id"] == gid), {}
                )
                self._actions_cache[a["action_name"]] = {
                    **a,
                    "action_group_name": group.get("action_group_name", ""),
                }
            logger.info("Using static fallback: %d groups, %d actions",
                        len(self._action_groups_cache), len(self._actions_cache))

    def _extract_row_data(self, result: Any) -> List[Dict[str, Any]]:
        """Extract row_data list from various API response formats."""
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            data = result.get("data", {})
            if isinstance(data, dict):
                rows = data.get("row_data", [])
                if isinstance(rows, list):
                    return rows
            if isinstance(data, list):
                return data
        return []

    async def _ensure_action_group_exists(
        self, token: str, group_name: str, tag: str = "ALL"
    ) -> Optional[str]:
        """
        Ensure an action group exists in the DB. If not, create it.
        Returns the action_group_id.
        """
        if self._action_groups_cache and group_name in self._action_groups_cache:
            return str(self._action_groups_cache[group_name].get("action_group_id", ""))

        # Create the group
        logger.info("Creating new action group: %s (tag=%s)", group_name, tag)
        try:
            result = await self.api.create_action_group(token, group_name, tag)
            gid = self.api.extract_id(result, "action_group_id")
            if not gid:
                gid = self.api.extract_id(result, "generated_id")
            if gid:
                # Update cache
                new_group = {
                    "action_group_id": int(gid),
                    "action_group_name": group_name,
                    "tag": tag,
                }
                if self._action_groups_cache is not None:
                    self._action_groups_cache[group_name] = new_group
                logger.info("Created action group '%s' with id=%s", group_name, gid)
                return gid
            else:
                logger.error("Created action group '%s' but could not get ID", group_name)
                return None
        except Exception as e:
            logger.error("Failed to create action group '%s': %s", group_name, e)
            return None

    async def _ensure_action_exists(
        self, token: str, group_name: str, action_name: str,
        is_value_required: int = 0,
    ) -> bool:
        """
        Ensure an action exists in the DB under its group. If not, create it.
        Returns True if the action exists or was created successfully.
        """
        if self._actions_cache and action_name in self._actions_cache:
            return True

        # Get the group ID
        group_id = None
        if self._action_groups_cache and group_name in self._action_groups_cache:
            group_id = str(
                self._action_groups_cache[group_name].get("action_group_id", "")
            )

        if not group_id:
            logger.error(
                "Cannot create action '%s' — group '%s' not found",
                action_name, group_name,
            )
            return False

        # Create the action
        logger.info("Creating new action: %s in group %s (id=%s)", action_name, group_name, group_id)
        try:
            result = await self.api.create_action(
                token, group_id, action_name, is_value_required
            )
            aid = self.api.extract_id(result, "action_id")
            if not aid:
                aid = self.api.extract_id(result, "generated_id")
            if aid:
                # Update cache
                if self._actions_cache is not None:
                    self._actions_cache[action_name] = {
                        "action_id": int(aid),
                        "action_name": action_name,
                        "action_group_id": int(group_id),
                        "action_group_name": group_name,
                        "is_value_required": is_value_required,
                    }
                logger.info("Created action '%s' with id=%s", action_name, aid)
                return True
            else:
                logger.warning("Created action '%s' but could not get ID — will proceed anyway", action_name)
                return True  # The RabbitMQ might succeed even if we can't get the ID
        except Exception as e:
            logger.error("Failed to create action '%s': %s", action_name, e)
            return False

    async def _auto_create_missing_items(
        self, token: str, new_items: List[Dict[str, Any]]
    ) -> None:
        """
        Auto-create any action groups and actions that don't exist in the DB.
        new_items comes from ai_engine.validate_and_fix_actions().
        """
        if not new_items:
            return

        # First pass: create action groups
        for item in new_items:
            if item["type"] == "action_group":
                await self._ensure_action_group_exists(
                    token,
                    item["action_group_name"],
                    item.get("tag", "ALL"),
                )

        # Second pass: create actions
        for item in new_items:
            if item["type"] == "action":
                # Ensure the group exists first
                await self._ensure_action_group_exists(
                    token, item["action_group_name"], "ALL"
                )
                await self._ensure_action_exists(
                    token,
                    item["action_group_name"],
                    item["action_name"],
                    item.get("is_value_required", 0),
                )

    # ─── Existing Methods (Updated) ─────────────────────────────────────

    def _extract_scanned_elements(self, scan_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract webElementList from the Element Tracker response."""
        try:
            if isinstance(scan_result, dict):
                resp = scan_result.get("response", {})
                if isinstance(resp, dict):
                    elements = resp.get("webElementList", [])
                    if isinstance(elements, list) and len(elements) > 0:
                        logger.info("Extracted %d elements from scan response", len(elements))
                        return elements

                data = scan_result.get("data", {})
                if isinstance(data, dict):
                    row_data = data.get("row_data", [])
                    if isinstance(row_data, list) and len(row_data) > 0:
                        return row_data

            elif isinstance(scan_result, list):
                return scan_result
        except Exception as e:
            logger.error("Error extracting scanned elements: %s", e)

        return []

    async def scan_url(
        self, token: str, project_id: str, url: str,
        screen_name: str = "", screen_description: str = "",
        tags: Optional[List[str]] = None,
        pre_req_test_case_id: str = "", force_url: str = "",
    ) -> Dict[str, Any]:
        """Phase 1: Create screen, scan for elements, auto-save them to DB."""
        progress = {"steps": [], "status": "running"}

        if not screen_name:
            meta = self.ai.generate_screen_metadata(url)
            screen_name = meta["screen_name"]
            screen_description = screen_description or meta["screen_description"]

        # Enforce correct force_url default based on prerequisite
        pre_req_id = str(pre_req_test_case_id or "").strip()
        if not pre_req_id or pre_req_id == "0":
            resolved_force_url = "1"
        else:
            resolved_force_url = "0" if force_url not in ("0", "1") else force_url

        # Step 1: Create screen
        screen_result = await self.api.create_screen(
            token, project_id, screen_name, url,
            screen_description or f"Auto-generated screen for {url}",
            pre_req_test_case_id=pre_req_id,
            force_url=resolved_force_url,
        )
        screen_id = self.api.extract_id(screen_result, "screen_id")
        if not screen_id:
            screen_id = self.api.extract_id(screen_result, "generated_id")
        if not screen_id:
            detail_msg = json.dumps(screen_result)[:500] if screen_result else "empty response"
            logger.error("Failed to extract screen_id from: %s", detail_msg)
            error_msg = "Failed to create screen"
            if isinstance(screen_result, dict):
                if "error" in screen_result:
                    error_msg = f"Failed to create screen: {screen_result['error']}"
                elif "message" in screen_result:
                    error_msg = f"Failed to create screen: {screen_result['message']}"
            return {"error": error_msg, "details": screen_result, "progress": progress}

        logger.info("Created screen: id=%s, name=%s", screen_id, screen_name)
        progress["steps"].append({"step": "create_screen", "status": "done", "screen_id": screen_id, "screen_name": screen_name})

        # Step 2: Scan for elements with all tags
        scan_tags = tags or ALL_TAGS
        all_scanned_elements = []

        for tag in scan_tags:
            try:
                logger.info("Scanning tag '%s' for screen %s...", tag, screen_id)
                scan_result = await self.api.scan_elements(token, project_id, screen_id, tag)
                found_elements = self._extract_scanned_elements(scan_result)
                for el in found_elements:
                    el["scanned_tag"] = tag
                all_scanned_elements.extend(found_elements)
                logger.info("Tag '%s': found %d elements", tag, len(found_elements))
            except Exception as e:
                logger.warning("Scan failed for tag '%s': %s", tag, e)

        progress["steps"].append({
            "step": "scan_elements", "status": "done",
            "elements_found": len(all_scanned_elements),
            "tags_scanned": len(scan_tags),
        })

        # Step 3: Generate clean, descriptive names for discovered elements
        ai_names: list = []
        try:
            ai_names = self.ai.generate_element_names(all_scanned_elements)
            logger.info("AI generated %d element names", len(ai_names))
        except Exception as e:
            logger.warning("AI element naming failed, using fallback: %s", e)

        # Step 4: Auto-save discovered elements to DB with clean names
        saved_count = 0
        for idx, el in enumerate(all_scanned_elements):
            try:
                # Use AI name if available, otherwise use local heuristic
                if ai_names and idx < len(ai_names) and ai_names[idx]:
                    element_name = ai_names[idx]
                else:
                    element_name = AIEngine.infer_element_name(el, idx)

                selector_type = "indexXPath"
                selector_value = el.get("indexXPath") or el.get("absoluteXPath") or el.get("cssSelector") or ""
                tag = el.get("tagName") or el.get("scanned_tag") or "unknown"
                screenshot = el.get("screenshotBase64") or ""

                if not selector_value:
                    logger.warning("Skipping element with no selector value: %s", element_name)
                    continue

                await self.api.create_web_element(
                    token, project_id, screen_id,
                    webelement_name=element_name,
                    selector_type=selector_type,
                    selector_value=selector_value,
                    tag=tag,
                    screenshot=screenshot,
                )
                saved_count += 1
            except Exception as e:
                logger.error("Failed to save element: %s", e)

        logger.info("Saved %d elements to DB with clean names", saved_count)
        progress["steps"].append({"step": "save_elements", "status": "done", "saved_count": saved_count})

        # Step 5: Fetch saved web elements from DB
        db_elements = await self.api.get_web_elements(token, project_id, screen_id)
        logger.info("Fetched %d elements from DB", len(db_elements))
        progress["steps"].append({"step": "fetch_elements", "status": "done", "db_elements": len(db_elements)})

        return {
            "status": "scanned",
            "screen_id": screen_id,
            "screen_name": screen_name,
            "screen_url": url,
            "project_id": project_id,
            "scanned_elements": all_scanned_elements,
            "db_elements": db_elements,
            "element_count": len(db_elements),
            "progress": progress,
        }

    async def generate_tests(
        self, token: str, project_id: str, screen_id: str,
        screen_url: str, screen_name: str,
        elements: List[Dict[str, Any]],
        multi_page_screens: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Phase 2: AI generates test actions and test cases. Returns preview."""
        progress = {"steps": [], "status": "running"}

        # Load action registry from DB for validation
        await self._load_action_registry(token)
        progress["steps"].append({"step": "load_action_registry", "status": "done"})

        # Generate test actions (AI engine now validates against DB)
        ai_actions = self.ai.generate_test_actions(elements, screen_url, screen_name)
        total_actions = sum(len(a.get("actions", [])) for a in ai_actions)
        progress["steps"].append({"step": "generate_actions", "status": "done", "actions_count": total_actions})

        if not ai_actions:
            logger.error("AI generated 0 test actions - possible API quota issue")
            return {
                "status": "error",
                "error": "AI could not generate test actions. Your Gemini API quota may be exhausted. Please check your API key and billing at https://aistudio.google.com/apikey",
                "screen_id": screen_id,
                "project_id": project_id,
                "ai_actions": [],
                "ai_test_cases": [],
                "progress": progress,
            }

        # Validate AI actions against DB and get list of new items to create
        ai_actions, new_items = self.ai.validate_and_fix_actions(ai_actions)
        if new_items:
            logger.info("Need to create %d new action groups/actions in DB", len(new_items))
            await self._auto_create_missing_items(token, new_items)
            progress["steps"].append({
                "step": "create_missing_actions",
                "status": "done",
                "items_created": len(new_items),
            })

        # Generate test cases
        ai_test_cases = self.ai.generate_test_cases(
            elements, ai_actions, screen_url, screen_name, multi_page_screens
        )
        progress["steps"].append({"step": "generate_test_cases", "status": "done", "test_cases_count": len(ai_test_cases)})

        return {
            "status": "generated",
            "screen_id": screen_id,
            "project_id": project_id,
            "ai_actions": ai_actions,
            "ai_test_cases": ai_test_cases,
            "progress": progress,
        }

    async def bulk_create(
        self, token: str, project_id: str, screen_id: str, screen_url: str,
        ai_actions: List[Dict[str, Any]],
        ai_test_cases: List[Dict[str, Any]],
        create_suite: bool = True,
        suite_name: str = "",
        create_job: bool = False,
        job_name: str = "",
        browser: str = "chrome",
        cron_format: str = "0 0 9 * * ?",
    ) -> Dict[str, Any]:
        """Phase 3: Bulk create all entities from AI suggestions."""
        progress = {"steps": [], "status": "running"}
        created_action_map = {}  # test_action_name -> test_action_id

        # Load action registry if not already loaded
        if not self._action_groups_cache:
            await self._load_action_registry(token)

        # Step 1: Create test actions for each element
        total_actions = 0
        for element_group in ai_actions:
            wid = str(element_group.get("webelement_id", ""))
            if not wid:
                continue
            for action in element_group.get("actions", []):
                try:
                    action_name = action.get("action_name", "Click")
                    action_group_name = action.get("action_group_name", "Button")

                    result = await self.api.create_test_action(
                        token, project_id, screen_id, wid,
                        action_name=action_name,
                        action_group_name=action_group_name,
                        test_action_name=action.get("test_action_name", f"Action_{total_actions}"),
                        test_action_value=action.get("test_action_value", ""),
                    )
                    action_id = self.api.extract_id(result, "test_action_id")
                    if not action_id:
                        action_id = self.api.extract_id(result, "generated_id")
                    if action_id:
                        created_action_map[action["test_action_name"]] = action_id
                        total_actions += 1
                except Exception as e:
                    logger.error("Create test action error: %s", e)

        progress["steps"].append({"step": "create_test_actions", "status": "done", "count": total_actions})

        # Step 2: Create test cases and link actions
        created_test_cases = []
        for tc in ai_test_cases:
            try:
                tc_result = await self.api.create_test_case(
                    token, project_id, screen_id,
                    test_case_name=tc.get("test_case_name", "Unnamed Test"),
                    test_case_url=tc.get("test_case_url", screen_url),
                )
                tc_id = self.api.extract_id(tc_result, "test_case_id")
                if not tc_id:
                    tc_id = self.api.extract_id(tc_result, "generated_id")
                if not tc_id:
                    continue

                # Link actions to this test case
                action_ids = []
                for seq in tc.get("actions_sequence", []):
                    mapped_id = created_action_map.get(seq.get("test_action_name", ""))
                    if mapped_id:
                        action_ids.append(mapped_id)

                if action_ids:
                    ids_str = ",".join(action_ids)
                    order_str = ",".join(str(i + 1) for i in range(len(action_ids)))
                    is_test_case_str = ",".join(["0"] * len(action_ids))
                    await self.api.add_actions_to_test_case(
                        token, project_id, screen_id, tc_id,
                        test_action_ids=ids_str, order_list=order_str,
                        update_type="cascade", is_test_case=is_test_case_str,
                    )

                created_test_cases.append({
                    "test_case_id": tc_id,
                    "test_case_name": tc.get("test_case_name"),
                    "actions_linked": len(action_ids),
                })
            except Exception as e:
                logger.error("Create test case error: %s", e)

        progress["steps"].append({"step": "create_test_cases", "status": "done", "count": len(created_test_cases)})

        # Step 3: Create test suite
        suite_id = None
        if create_suite and created_test_cases:
            suite_name = suite_name or f"Auto Suite - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
            suite_result = await self.api.create_test_suite(token, project_id, suite_name)
            suite_id = self.api.extract_id(suite_result, "test_suite_id")
            if not suite_id:
                suite_id = self.api.extract_id(suite_result, "generated_id")

            if suite_id:
                tc_ids = ",".join(tc["test_case_id"] for tc in created_test_cases)
                order = ",".join(str(i + 1) for i in range(len(created_test_cases)))
                await self.api.add_test_cases_to_suite(
                    token, project_id, suite_id, tc_ids, order, screen_id,
                )
                progress["steps"].append({"step": "create_test_suite", "status": "done", "suite_id": suite_id, "suite_name": suite_name})

        # Step 4: Create job (optional)
        job_id = None
        if create_job and suite_id:
            job_name = job_name or f"Auto Job - {suite_name}"
            job_result = await self.api.create_job(
                token, project_id, job_name, int(suite_id), browser, cron_format, True,
            )
            job_id = self.api.extract_id(job_result, "job_id")
            if not job_id:
                job_id = self.api.extract_id(job_result, "generated_id")
            if job_id:
                progress["steps"].append({"step": "create_job", "status": "done", "job_id": job_id})

        progress["status"] = "completed"

        return {
            "status": "created",
            "project_id": project_id,
            "screen_id": screen_id,
            "test_actions_created": total_actions,
            "test_cases_created": created_test_cases,
            "test_suite_id": suite_id,
            "job_id": job_id,
            "progress": progress,
        }

    async def full_pipeline(
        self, token: str, project_id: str, url: str,
        screen_name: str = "", screen_description: str = "",
        create_suite: bool = True, create_job: bool = True,
        browser: str = "chrome",
        multi_page_urls: Optional[List[str]] = None,
        pre_req_test_case_id: str = "", force_url: str = "",
    ) -> Dict[str, Any]:
        """Execute the complete URL-to-test pipeline in one shot."""
        all_results = []

        # Load action registry once for the whole pipeline
        await self._load_action_registry(token)

        # Process main URL
        urls_to_process = [{"url": url, "name": screen_name, "desc": screen_description}]
        if multi_page_urls:
            for mp_url in multi_page_urls:
                urls_to_process.append({"url": mp_url, "name": "", "desc": ""})

        multi_page_screens = []
        for i, url_info in enumerate(urls_to_process):
            # Phase 1: Scan
            scan = await self.scan_url(
                token, project_id, url_info["url"], url_info["name"], url_info["desc"],
                pre_req_test_case_id=pre_req_test_case_id if i == 0 else "",
                force_url=force_url if i == 0 else "",
            )
            if "error" in scan:
                all_results.append(scan)
                continue

            multi_page_screens.append({
                "screen_id": scan["screen_id"],
                "screen_name": scan["screen_name"],
                "screen_url": scan["screen_url"],
            })

            # Phase 2: Generate
            gen = await self.generate_tests(
                token, project_id, scan["screen_id"], scan["screen_url"],
                scan["screen_name"], scan["db_elements"],
                multi_page_screens=multi_page_screens if len(urls_to_process) > 1 else None,
            )

            # Phase 3: Create
            is_last = i == len(urls_to_process) - 1
            result = await self.bulk_create(
                token, project_id, scan["screen_id"], scan["screen_url"],
                gen["ai_actions"], gen["ai_test_cases"],
                create_suite=create_suite and is_last,
                create_job=create_job and is_last,
                browser=browser,
            )
            all_results.append({**scan, **gen, **result})

        return {
            "status": "pipeline_complete",
            "screens_processed": len(all_results),
            "results": all_results,
        }
