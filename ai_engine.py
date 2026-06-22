"""
AVT AI Engine — Uses Gemini LLM to intelligently generate test actions and test cases
from discovered web elements.

Uses the ACTUAL action groups and actions from the AVT database to ensure
generated test actions match what the system expects.

Supports:
- Functional testing (click, type, submit)
- Validation testing (assert element exists, verify text)
- Negative testing (empty forms, invalid input)
- Multi-page flow awareness
"""

import json
import logging
import re
from typing import List, Dict, Any, Optional

from langchain_google_genai import ChatGoogleGenerativeAI

logger = logging.getLogger(__name__)


# ─── DB Reference Data ───────────────────────────────────────────────────────
# These are the actual action groups and actions in the AVT database.
# The AI prompt MUST only use these exact names.

ACTION_GROUPS_DB = [
    {"action_group_id": 1, "action_group_name": "Button", "tag": "button,anchor"},
    {"action_group_id": 2, "action_group_name": "Condition", "tag": "ALL"},
    {"action_group_id": 3, "action_group_name": "Dragable", "tag": "draggable,droppable"},
    {"action_group_id": 4, "action_group_name": "Error_Handling", "tag": "alert,image"},
    {"action_group_id": 5, "action_group_name": "General", "tag": "GENERAL"},
    {"action_group_id": 6, "action_group_name": "Images", "tag": "image"},
    {"action_group_id": 7, "action_group_name": "Input", "tag": "input,input,textarea"},
    {"action_group_id": 8, "action_group_name": "Logging", "tag": "image"},
    {"action_group_id": 9, "action_group_name": "Navigation", "tag": "browser,page,iframe"},
    {"action_group_id": 10, "action_group_name": "Selection_Element", "tag": "input,checkbox,radio,dropdown"},
    {"action_group_id": 11, "action_group_name": "Sync", "tag": "ALL"},
    {"action_group_id": 12, "action_group_name": "Validation", "tag": "ALL"},
]

ACTIONS_DB = [
    # Button group (1)
    {"action_id": 1, "action_name": "Click", "action_group_id": 1, "is_value_required": 0},
    {"action_id": 2, "action_name": "Double_click", "action_group_id": 1, "is_value_required": 0},
    {"action_id": 3, "action_name": "Right_click", "action_group_id": 1, "is_value_required": 0},
    {"action_id": 4, "action_name": "Submit_Form", "action_group_id": 1, "is_value_required": 0},
    {"action_id": 5, "action_name": "Click_Image", "action_group_id": 1, "is_value_required": 0},
    {"action_id": 6, "action_name": "Wait_for_Element_Clickability", "action_group_id": 1, "is_value_required": 1},
    {"action_id": 7, "action_name": "Hover", "action_group_id": 1, "is_value_required": 0},
    {"action_id": 8, "action_name": "Interact_with_Image_Maps", "action_group_id": 1, "is_value_required": 0},
    # Condition group (2)
    {"action_id": 9, "action_name": "Conditional_Statements", "action_group_id": 2, "is_value_required": 0},
    {"action_id": 10, "action_name": "Check_Element_Existence", "action_group_id": 2, "is_value_required": 0},
    {"action_id": 11, "action_name": "Evaluate_Element_Visibility", "action_group_id": 2, "is_value_required": 0},
    {"action_id": 12, "action_name": "Handle_Dynamic_Content", "action_group_id": 2, "is_value_required": 0},
    {"action_id": 13, "action_name": "Conditional_Clicks", "action_group_id": 2, "is_value_required": 0},
    {"action_id": 14, "action_name": "Dynamic_Element_Identification", "action_group_id": 2, "is_value_required": 0},
    {"action_id": 15, "action_name": "Check_for_Element_Interactions", "action_group_id": 2, "is_value_required": 0},
    {"action_id": 16, "action_name": "Conditional_Navigations", "action_group_id": 2, "is_value_required": 0},
    {"action_id": 17, "action_name": "Execute_Custom_Scripts_Conditionally", "action_group_id": 2, "is_value_required": 0},
    {"action_id": 18, "action_name": "Check_for_Element_State", "action_group_id": 2, "is_value_required": 0},
    # Dragable group (3)
    {"action_id": 19, "action_name": "Locate_Draggable_Element", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 20, "action_name": "Drag_and_Drop_Action", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 21, "action_name": "Drag_by_Offset", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 22, "action_name": "Use_Actions_Class", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 23, "action_name": "JavaScript_Draggable_Interaction", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 24, "action_name": "Handle_Draggable_Events", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 25, "action_name": "Handle_Droppable_Areas", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 26, "action_name": "Drag_Multiple_Elements", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 27, "action_name": "Simulate_Drag_and_Hold", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 28, "action_name": "Dynamic_Draggable_Elements", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 29, "action_name": "Simulate_Dragging_Over_Distance", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 30, "action_name": "Drag_with_Keyboard_Controls", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 31, "action_name": "Handle_Drag_Handles", "action_group_id": 3, "is_value_required": 0},
    {"action_id": 32, "action_name": "Perform_Sequential_Drags", "action_group_id": 3, "is_value_required": 0},
    # Error_Handling group (4)
    {"action_id": 33, "action_name": "Handle_Browser_Alerts", "action_group_id": 4, "is_value_required": 1},
    {"action_id": 34, "action_name": "Handle_Image_Pop-ups", "action_group_id": 4, "is_value_required": 0},
    {"action_id": 35, "action_name": "Handle_Broken_Images", "action_group_id": 4, "is_value_required": 0},
    # General group (5)
    {"action_id": 36, "action_name": "Wait", "action_group_id": 5, "is_value_required": 1},
    {"action_id": 37, "action_name": "Get_Element_Text", "action_group_id": 5, "is_value_required": 0},
    {"action_id": 38, "action_name": "Get_Element_Attribute", "action_group_id": 5, "is_value_required": 1},
    {"action_id": 39, "action_name": "Get_CSS_Value", "action_group_id": 5, "is_value_required": 1},
    # Images group (6)
    {"action_id": 40, "action_name": "Extract_Image_Information", "action_group_id": 6, "is_value_required": 0},
    {"action_id": 41, "action_name": "Extract_Image_Data", "action_group_id": 6, "is_value_required": 0},
    # Input group (7)
    {"action_id": 42, "action_name": "Enter_Text", "action_group_id": 7, "is_value_required": 1},
    {"action_id": 43, "action_name": "Clear_Text", "action_group_id": 7, "is_value_required": 0},
    {"action_id": 44, "action_name": "Append_Text", "action_group_id": 7, "is_value_required": 0},
    {"action_id": 45, "action_name": "Enter_Key_Press", "action_group_id": 7, "is_value_required": 0},
    {"action_id": 46, "action_name": "Masked_Input_Handling", "action_group_id": 7, "is_value_required": 0},
    {"action_id": 47, "action_name": "Input_Formatting", "action_group_id": 7, "is_value_required": 0},
    {"action_id": 48, "action_name": "Type", "action_group_id": 7, "is_value_required": 1},
    {"action_id": 49, "action_name": "Select_All", "action_group_id": 7, "is_value_required": 0},
    {"action_id": 50, "action_name": "Upload_File", "action_group_id": 7, "is_value_required": 1},
    {"action_id": 51, "action_name": "Adjust_Slider", "action_group_id": 7, "is_value_required": 1},
    # Logging group (8)
    {"action_id": 52, "action_name": "Log_Image_Interactions", "action_group_id": 8, "is_value_required": 0},
    # Navigation group (9)
    {"action_id": 53, "action_name": "Navigate_Back/Forward", "action_group_id": 9, "is_value_required": 0},
    {"action_id": 54, "action_name": "Refresh_Page", "action_group_id": 9, "is_value_required": 0},
    {"action_id": 55, "action_name": "Navigate_to_Element", "action_group_id": 9, "is_value_required": 0},
    {"action_id": 56, "action_name": "Switch_Frames", "action_group_id": 9, "is_value_required": 0},
    {"action_id": 57, "action_name": "Switch_to_Default_Content", "action_group_id": 9, "is_value_required": 0},
    {"action_id": 58, "action_name": "Navigate", "action_group_id": 9, "is_value_required": 0},
    {"action_id": 59, "action_name": "Handle_Scrolling", "action_group_id": 9, "is_value_required": 0},
    {"action_id": 60, "action_name": "Switch_Between_Frames", "action_group_id": 9, "is_value_required": 0},
    {"action_id": 61, "action_name": "Switch_to_Window_or_Tab", "action_group_id": 9, "is_value_required": 1},
    {"action_id": 62, "action_name": "Close_Current_Tab", "action_group_id": 9, "is_value_required": 0},
    {"action_id": 63, "action_name": "Get_Current_URL", "action_group_id": 9, "is_value_required": 0},
    {"action_id": 64, "action_name": "Manage_Cookies", "action_group_id": 9, "is_value_required": 1},
    # Selection_Element group (10)
    {"action_id": 65, "action_name": "Select_All", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 66, "action_name": "Enable/Disable", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 67, "action_name": "Check/Uncheck", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 68, "action_name": "Select/Deselect", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 69, "action_name": "Select_Radio_Button", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 70, "action_name": "Multi-Select_Dropdown", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 71, "action_name": "Get_List_of_Options", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 72, "action_name": "Select_by_Index,_Text,_or_Value", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 73, "action_name": "Select_by_Partial_Text", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 74, "action_name": "Select_All/None_in_Multi-Select", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 75, "action_name": "Handle_Dynamic_Dropdowns", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 76, "action_name": "Handle_Auto-Suggest_Dropdowns", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 77, "action_name": "Handle_Grouped_Options", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 78, "action_name": "Handle_Cascading_Dropdowns", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 79, "action_name": "Randomly_Select_Option", "action_group_id": 10, "is_value_required": 0},
    {"action_id": 80, "action_name": "Handle_Custom_Dropdowns", "action_group_id": 10, "is_value_required": 0},
    # Sync group (11)
    {"action_id": 81, "action_name": "Handle_Page_Load_Delays", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 82, "action_name": "Wait_for_Element_Visibility", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 83, "action_name": "Wait_for_Animations_to_Complete", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 84, "action_name": "Wait_for_Element_Presence", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 85, "action_name": "Wait_for_Element_Absence", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 86, "action_name": "Implicit_Waits", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 87, "action_name": "Explicit_Waits", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 88, "action_name": "Wait_for_Element_Clickability", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 89, "action_name": "Fluent_Waits", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 90, "action_name": "Sleep_or_Pause_Execution", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 91, "action_name": "Wait_for_AJAX_Calls", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 92, "action_name": "Dynamic_Waits", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 93, "action_name": "Wait_for_Angular/React/Other_Frameworks", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 94, "action_name": "Wait_for_Pop-ups", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 95, "action_name": "Wait_for_JavaScript_Events", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 96, "action_name": "Conditional_Waits", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 97, "action_name": "Wait_for_Element_Animation", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 98, "action_name": "Wait_for_Specific_Text", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 99, "action_name": "Handle_Unpredictable_Delays", "action_group_id": 11, "is_value_required": 1},
    {"action_id": 100, "action_name": "Wait_for_Page_Load_State", "action_group_id": 11, "is_value_required": 1},
    # Validation group (12)
    {"action_id": 101, "action_name": "Verify_Text_Presence", "action_group_id": 12, "is_value_required": 1},
    {"action_id": 102, "action_name": "Verify_Selected_Option", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 103, "action_name": "Verify_Checkbox/Radio_Button_State", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 104, "action_name": "Verify_Default_Selections", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 105, "action_name": "Check_Element_State_After_Drop", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 106, "action_name": "Verify_Image_Presence", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 107, "action_name": "Verify_Image_Properties", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 108, "action_name": "Compare_Images", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 109, "action_name": "Validate_Image_Content", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 110, "action_name": "Verify_Image_Link", "action_group_id": 12, "is_value_required": 1},
    {"action_id": 111, "action_name": "Check_Image_Visibility", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 112, "action_name": "Verify_Element_Presence", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 113, "action_name": "Check_URL", "action_group_id": 12, "is_value_required": 1},
    {"action_id": 114, "action_name": "Verify_Page_Title", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 115, "action_name": "Check_Element_Visibility", "action_group_id": 12, "is_value_required": 1},
    {"action_id": 116, "action_name": "Verify_Element_State", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 117, "action_name": "Compare_Text_Values", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 118, "action_name": "Verify_Attribute_Values", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 119, "action_name": "Check_CSS_Styles", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 120, "action_name": "Validate_Form_Submission", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 121, "action_name": "Verify_Error_Messages", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 122, "action_name": "Compare_Element_Properties", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 123, "action_name": "Validate_Hyperlinks", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 124, "action_name": "Verify_Page_Load", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 125, "action_name": "Check_for_Broken_Links", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 126, "action_name": "Verify_Element_Content", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 127, "action_name": "Validate_Numeric_Values", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 128, "action_name": "Compare_Date_and_Time", "action_group_id": 12, "is_value_required": 1},
    {"action_id": 129, "action_name": "Verify_Element_Order", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 130, "action_name": "Check_for_Duplicate_Elements", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 131, "action_name": "Validate_Response_Codes", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 132, "action_name": "Verify_Security_Elements", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 133, "action_name": "Compare_Screenshots", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 134, "action_name": "Verify_Input_Value", "action_group_id": 12, "is_value_required": 1},
    {"action_id": 135, "action_name": "Validate_Input_Type", "action_group_id": 12, "is_value_required": 1},
    {"action_id": 136, "action_name": "Verify_Element_Is_Enabled", "action_group_id": 12, "is_value_required": 0},
    {"action_id": 137, "action_name": "Verify_Element_Is_Selected", "action_group_id": 12, "is_value_required": 0},
]

# ─── Mapping: old AI names → real DB names ───────────────────────────────────
# This maps the names the AI might hallucinate to the correct DB action names.
_LEGACY_ACTION_NAME_MAP = {
    # Old AI "Input Actions" group → DB "Input" group
    "Send Keys": ("Input", "Enter_Text"),
    "Send_Keys": ("Input", "Enter_Text"),
    "Clear": ("Input", "Clear_Text"),
    "Type Text": ("Input", "Type"),
    "Enter Text": ("Input", "Enter_Text"),
    "Clear Text": ("Input", "Clear_Text"),
    "Append Text": ("Input", "Append_Text"),
    # Old AI "Click Actions" group → DB "Button" group
    "Click": ("Button", "Click"),
    "Double Click": ("Button", "Double_click"),
    "Double_Click": ("Button", "Double_click"),
    "Right Click": ("Button", "Right_click"),
    "Right_Click": ("Button", "Right_click"),
    "Submit Form": ("Button", "Submit_Form"),
    "Submit": ("Button", "Submit_Form"),
    "Hover": ("Button", "Hover"),
    # Old AI "Assert Actions" → DB "Validation" group
    "Assert Element Present": ("Validation", "Verify_Element_Presence"),
    "Assert_Element_Present": ("Validation", "Verify_Element_Presence"),
    "Assert Text": ("Validation", "Verify_Text_Presence"),
    "Assert_Text": ("Validation", "Verify_Text_Presence"),
    "Assert Value": ("Validation", "Verify_Input_Value"),
    "Assert_Value": ("Validation", "Verify_Input_Value"),
    "Assert Element Visible": ("Validation", "Check_Element_Visibility"),
    "Assert_Element_Visible": ("Validation", "Check_Element_Visibility"),
    "Verify Element Present": ("Validation", "Verify_Element_Presence"),
    "Verify Text": ("Validation", "Verify_Text_Presence"),
    "Check Visibility": ("Validation", "Check_Element_Visibility"),
    # Old AI "Wait Actions" → DB "Sync" group
    "Wait For Element": ("Sync", "Wait_for_Element_Presence"),
    "Wait_For_Element": ("Sync", "Wait_for_Element_Presence"),
    "Wait For Visible": ("Sync", "Wait_for_Element_Visibility"),
    "Wait_For_Visible": ("Sync", "Wait_for_Element_Visibility"),
    "Wait": ("General", "Wait"),
    # Old AI "Navigation Actions" → DB "Navigation" group
    "Navigate To": ("Navigation", "Navigate"),
    "Navigate_To": ("Navigation", "Navigate"),
    "Refresh": ("Navigation", "Refresh_Page"),
    "Refresh_Page": ("Navigation", "Refresh_Page"),
    "Navigate Back": ("Navigation", "Navigate_Back/Forward"),
}

# Old AI group names → real DB group names
_LEGACY_GROUP_NAME_MAP = {
    "Input Actions": "Input",
    "Input_Actions": "Input",
    "Click Actions": "Button",
    "Click_Actions": "Button",
    "Assert Actions": "Validation",
    "Assert_Actions": "Validation",
    "Wait Actions": "Sync",
    "Wait_Actions": "Sync",
    "Navigation Actions": "Navigation",
    "Navigation_Actions": "Navigation",
}


class AIEngine:
    """AI-powered test generation engine using Google Gemini."""

    FALLBACK_MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"]

    def __init__(self, google_api_key: str, model: str = "gemini-2.5-flash-lite", temperature: float = 0.2):
        self.google_api_key = google_api_key
        self.temperature = temperature
        self.primary_model = model
        self.llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=google_api_key,
            temperature=temperature,
        )
        # Build lookup indexes
        self._group_by_id = {g["action_group_id"]: g for g in ACTION_GROUPS_DB}
        self._group_by_name = {g["action_group_name"]: g for g in ACTION_GROUPS_DB}
        self._actions_by_group = {}
        for a in ACTIONS_DB:
            gid = a["action_group_id"]
            self._actions_by_group.setdefault(gid, []).append(a)
        self._action_name_set = {a["action_name"] for a in ACTIONS_DB}

    def _invoke_with_fallback(self, prompt: str) -> str:
        """Invoke LLM with fallback to alternative models on quota errors."""
        models_to_try = [self.primary_model] + [m for m in self.FALLBACK_MODELS if m != self.primary_model]

        last_error = None
        for model_name in models_to_try:
            try:
                llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=self.google_api_key,
                    temperature=self.temperature,
                )
                logger.info("Trying model: %s", model_name)
                response = llm.invoke(prompt)
                logger.info("Success with model: %s", model_name)
                return response.content
            except Exception as e:
                error_str = str(e)
                # API key errors are not retryable — fail fast with clear message
                if "API_KEY_INVALID" in error_str or "API key expired" in error_str:
                    logger.error("API key invalid/expired: %s", error_str[:200])
                    raise Exception(
                        "GOOGLE_API_KEY is invalid or expired. "
                        "Please update the key in /opt/staging/avt/rag_pipeline/.env "
                        "and restart the RAG pipeline. Get a new key at https://aistudio.google.com/apikey"
                    ) from e
                if "429" in error_str or "ResourceExhausted" in error_str or "quota" in error_str.lower():
                    logger.warning("Model %s quota exhausted, trying next...", model_name)
                    last_error = e
                    continue
                else:
                    raise e

        raise last_error or Exception("All Gemini models quota exhausted")

    def _extract_json(self, text: str) -> Any:
        """Extract valid JSON from LLM response text."""
        text = re.sub(r"```json\s*", "", text)
        text = re.sub(r"```\s*$", "", text)
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        m = re.search(r"(\[.*\])", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass

        m = re.search(r"(\{.*\})", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass

        logger.error("Could not extract JSON from LLM response: %s", text[:300])
        return None

    # ─── Tag → Action Group Mapping ─────────────────────────────────────

    def _get_groups_for_tag(self, tag: str) -> List[Dict[str, Any]]:
        """Return the action groups applicable to an element's HTML tag."""
        tag_lower = tag.lower().strip()
        applicable = []
        for g in ACTION_GROUPS_DB:
            group_tags = g["tag"]
            # Groups with tag "ALL" or "GENERAL" apply to all element types
            if group_tags in ("ALL", "GENERAL"):
                applicable.append(g)
                continue
            # Check if the element's tag matches any of the group's tags
            group_tag_list = [t.strip().lower() for t in group_tags.split(",")]
            # Map common HTML tags to group tag keywords
            tag_aliases = {
                "input": ["input"],
                "button": ["button"],
                "a": ["anchor", "button"],
                "select": ["dropdown", "input"],
                "textarea": ["textarea", "input"],
                "checkbox": ["checkbox", "input"],
                "radio": ["radio", "input"],
                "img": ["image"],
                "iframe": ["iframe"],
            }
            element_tags = tag_aliases.get(tag_lower, [tag_lower])
            if any(et in group_tag_list for et in element_tags):
                applicable.append(g)
        return applicable

    def _get_actions_for_groups(self, groups: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        """Return a dict of group_name → [action_names] for the given groups."""
        result = {}
        for g in groups:
            gid = g["action_group_id"]
            actions = self._actions_by_group.get(gid, [])
            result[g["action_group_name"]] = [a["action_name"] for a in actions]
        return result

    def _build_valid_actions_reference(self, tag: str) -> str:
        """Build a text reference of valid action groups and actions for a given tag."""
        groups = self._get_groups_for_tag(tag)
        group_actions = self._get_actions_for_groups(groups)
        lines = []
        for gname, actions in group_actions.items():
            actions_str = ", ".join(actions)
            lines.append(f'  - Group "{gname}": {actions_str}')
        return "\n".join(lines)

    # ─── Post-Process: Validate & Map AI Output ─────────────────────────

    def _resolve_action(self, action_group_name: str, action_name: str) -> tuple:
        """
        Resolve an AI-generated action_group_name + action_name to valid DB entries.
        Returns (resolved_group_name, resolved_action_name, is_new).
        is_new=True means this action doesn't exist in the DB and should be created.
        """
        # Step 1: Check if the legacy mapping has a direct match for the action_name
        if action_name in _LEGACY_ACTION_NAME_MAP:
            mapped = _LEGACY_ACTION_NAME_MAP[action_name]
            return mapped[0], mapped[1], False

        # Step 2: Resolve the action_group_name
        resolved_group = action_group_name
        if action_group_name in _LEGACY_GROUP_NAME_MAP:
            resolved_group = _LEGACY_GROUP_NAME_MAP[action_group_name]

        # Check if group exists in DB
        group_exists = resolved_group in self._group_by_name

        # Step 3: Normalize the action_name (add underscores)
        normalized_action = action_name.replace(" ", "_")

        # Step 4: Check if the action exists in the DB
        if normalized_action in self._action_name_set:
            return resolved_group, normalized_action, not group_exists

        # Step 5: Try fuzzy match — check if the normalized name is close to any DB action
        best_match = self._fuzzy_match_action(normalized_action, resolved_group)
        if best_match:
            return resolved_group, best_match, False

        # Step 6: No match found — this is a new action that needs to be created
        logger.info(
            "No DB match for action '%s' in group '%s' — will be created as new",
            action_name, resolved_group,
        )
        return resolved_group, normalized_action, True

    def _fuzzy_match_action(self, action_name: str, group_name: str) -> Optional[str]:
        """Try to find the closest matching action in the DB for a given group."""
        group = self._group_by_name.get(group_name)
        if not group:
            return None

        gid = group["action_group_id"]
        group_actions = self._actions_by_group.get(gid, [])

        action_lower = action_name.lower().replace("_", "")
        for a in group_actions:
            db_lower = a["action_name"].lower().replace("_", "")
            # Exact match after normalization
            if action_lower == db_lower:
                return a["action_name"]
            # Substring match (e.g., "entertext" in "enter_text")
            if action_lower in db_lower or db_lower in action_lower:
                return a["action_name"]

        return None

    def validate_and_fix_actions(
        self, ai_actions: List[Dict[str, Any]]
    ) -> tuple:
        """
        Validate all AI-generated actions against the DB.
        Returns (fixed_actions, new_items_to_create).
        new_items_to_create is a list of dicts: {action_group_name, action_name, tag, is_value_required}
        """
        new_items = []
        new_groups = set()

        for element_group in ai_actions:
            for action in element_group.get("actions", []):
                orig_group = action.get("action_group_name", "")
                orig_action = action.get("action_name", "")

                resolved_group, resolved_action, is_new = self._resolve_action(
                    orig_group, orig_action
                )

                # Update the action in-place
                action["action_group_name"] = resolved_group
                action["action_name"] = resolved_action

                if is_new:
                    # Check if the group itself is new
                    if resolved_group not in self._group_by_name and resolved_group not in new_groups:
                        new_groups.add(resolved_group)
                        # Determine tag for the new group based on element
                        el_tag = element_group.get("tag", "ALL")
                        new_items.append({
                            "type": "action_group",
                            "action_group_name": resolved_group,
                            "tag": el_tag,
                        })

                    new_items.append({
                        "type": "action",
                        "action_group_name": resolved_group,
                        "action_name": resolved_action,
                        "is_value_required": 1 if action.get("test_action_value") else 0,
                    })

        return ai_actions, new_items

    # ─── Generate Test Actions ──────────────────────────────────────────

    def generate_test_actions(
        self,
        web_elements: List[Dict[str, Any]],
        screen_url: str,
        screen_name: str,
    ) -> List[Dict[str, Any]]:
        """
        Given a list of web elements, generate appropriate test actions.
        Uses the actual DB action groups and action names.

        Returns a list of dicts like:
        [
          {
            "webelement_id": "123",
            "webelement_name": "Username Input",
            "tag": "input",
            "actions": [
              {
                "action_name": "Enter_Text",
                "action_group_name": "Input",
                "test_action_name": "EnterValidUsername",
                "test_action_value": "{{ASK_USER:valid_email}}"
              },
              ...
            ]
          }
        ]
        """
        elements_summary = self._summarize_elements(web_elements)

        # Build per-tag valid action reference
        tags_seen = set()
        for el in elements_summary:
            tags_seen.add(el.get("tag", "").lower())

        valid_actions_by_tag = {}
        for tag in tags_seen:
            valid_actions_by_tag[tag] = self._build_valid_actions_reference(tag)

        valid_actions_section = ""
        for tag, ref in valid_actions_by_tag.items():
            valid_actions_section += f'\nFor elements with tag="{tag}":\n{ref}\n'

        prompt = f"""You are an expert test automation engineer. Analyze the following web elements from the screen "{screen_name}" (URL: {screen_url}) and generate appropriate test actions for each element.

WEB ELEMENTS:
{json.dumps(elements_summary, indent=2)}

### STRICT DATABASE CONSTRAINT ###
You MUST use ONLY the exact action_group_name and action_name values listed below.
These come directly from the AVT database. Do NOT modify, rename, paraphrase, or invent names.

FORBIDDEN NAMES (DO NOT USE THESE):
- "Input Actions", "Input_Actions" — use "Input" instead
- "Click Actions", "Click_Actions" — use "Button" instead
- "Assert Actions", "Assert_Actions" — use "Validation" instead
- "Wait Actions", "Wait_Actions" — use "Sync" instead
- "Navigation Actions", "Navigation_Actions" — use "Navigation" instead
- "Send Keys", "Send_Keys" — use "Enter_Text" instead
- "Clear" — use "Clear_Text" instead
- "Type Text" — use "Type" instead
- "Submit", "Submit Form" — use "Submit_Form" instead
- "Assert Element Present" — use "Verify_Element_Presence" instead
- "Assert Text" — use "Verify_Text_Presence" instead
- "Wait For Element" — use "Wait_for_Element_Presence" instead
Using ANY of these forbidden names will cause a system failure.

VALID ACTION GROUPS AND ACTIONS BY ELEMENT TAG:
{valid_actions_section}

RULES:
1. For each web element, generate test actions covering:
   - **Functional testing**: For input fields use group "Input" with actions like "Enter_Text", "Clear_Text", "Type". For buttons use group "Button" with actions like "Click", "Submit_Form". For links use "Button" with "Click".
   - **Validation testing**: Use group "Validation" with actions like "Verify_Element_Presence", "Verify_Text_Presence", "Check_Element_Visibility"
   - **Sync/Wait**: Use group "Sync" with actions like "Wait_for_Element_Visibility", "Wait_for_Element_Presence"
   - **Negative testing**: For input fields, use "Input" → "Enter_Text" with empty or invalid values

2. For input fields (tag=input, textarea):
   - Use "Input" → "Enter_Text" (is_value_required=1) with a test value
   - Use "Input" → "Clear_Text" for clearing the field
   - **CRITICAL RULE FOR VALID/REAL CREDENTIALS**: When a test flow needs REAL/VALID login credentials (email, username, password) for a positive/happy-path/functional test (e.g. "Login with valid credentials"), you MUST NOT invent dummy values like "testuser@example.com" or "TestPassword123!". Instead:
     * For email/username fields: set test_action_value to exactly: {{ASK_USER:valid_email}}
     * For password fields: set test_action_value to exactly: {{ASK_USER:valid_password}}
     * These placeholders tell the system to prompt the real user for their actual credentials.
   - For NEGATIVE tests (invalid login, empty fields, wrong format), use dummy invalid values like "invalid-email", "wrongpassword", or empty string. Do NOT use {{ASK_USER:...}} placeholders for negative tests.


3. For buttons (tag=button, a):
   - Use "Button" → "Click"
   - If it's a submit button, use "Button" → "Submit_Form"

4. For select/dropdown elements:
   - Use "Selection_Element" → "Select_by_Index,_Text,_or_Value" or "Select/Deselect"

5. Each test action must have a "test_action_name" that is descriptive and unique (e.g., "WaitForUsernameInput", "EnterValidUsername", "ClearUsernameInput").

6. If is_value_required=1 for an action, you MUST provide a test_action_value. If is_value_required=0, set test_action_value to empty string.

7. REMINDER: Double-check that every action_group_name and action_name you output exactly matches one from the VALID list above. No exceptions.

Return ONLY valid JSON in this exact format:
[
  {{
    "webelement_id": "<id from input>",
    "webelement_name": "<name from input>",
    "tag": "<tag from input>",
    "actions": [
      {{
        "action_name": "<EXACT action name from DB list above>",
        "action_group_name": "<EXACT group name from DB list above>",
        "test_action_name": "<descriptive unique name>",
        "test_action_value": "<value if is_value_required=1, empty string otherwise>"
      }}
    ]
  }}
]
"""

        try:
            elements_summary_json = json.dumps(elements_summary, indent=2)
            logger.info(
                "AI generate_test_actions: %d elements, summary=%s",
                len(web_elements), elements_summary_json[:300],
            )
            content = self._invoke_with_fallback(prompt)
            logger.info(
                "AI generate_test_actions: raw response length=%d, first300=%s",
                len(content), content[:300],
            )
            result = self._extract_json(content)
            if result and isinstance(result, list):
                # Post-process: validate and fix action names against DB
                result, new_items = self.validate_and_fix_actions(result)
                if new_items:
                    logger.info(
                        "AI generated %d new action items to create in DB: %s",
                        len(new_items), json.dumps(new_items)[:500],
                    )
                logger.info("AI generated test actions for %d elements", len(result))
                return result
            logger.warning("AI returned no valid test actions. Raw response: %s", content[:500])
            return []
        except Exception as e:
            logger.error("AI test action generation error: %s", e, exc_info=True)
            return []

    # ─── Generate Test Cases ────────────────────────────────────────────

    def generate_test_cases(
        self,
        web_elements: List[Dict[str, Any]],
        test_actions: List[Dict[str, Any]],
        screen_url: str,
        screen_name: str,
        multi_page_screens: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Given web elements and their test actions, generate logical test cases
        that group related actions into meaningful test flows.

        Returns a list of dicts:
        [
          {
            "test_case_name": "Login with valid credentials",
            "description": "Tests successful login flow",
            "test_case_url": "https://...",
            "actions_sequence": [
              {"webelement_id": "...", "test_action_name": "...", "order": 1},
              ...
            ]
          }
        ]
        """
        multi_page_context = ""
        if multi_page_screens:
            multi_page_context = f"""

MULTI-PAGE FLOW CONTEXT:
This screen is part of a multi-page flow. Other screens in the flow:
{json.dumps([{"name": s.get("screen_name"), "url": s.get("screen_url")} for s in multi_page_screens], indent=2)}

Generate test cases that consider the full user journey across these screens where applicable.
For example, if there's a Login screen followed by a Dashboard screen, create a test case
that logs in and then verifies the dashboard loads correctly.
"""

        prompt = f"""You are an expert QA engineer. Create logical test cases from the following web elements and test actions for the screen "{screen_name}" (URL: {screen_url}).

WEB ELEMENTS AND THEIR TEST ACTIONS:
{json.dumps(test_actions, indent=2)}
{multi_page_context}

REQUIREMENTS:
1. Group related actions into meaningful test cases. For example:
   - "Login with valid credentials" = fill username + fill password + click login + assert success
   - "Login with empty credentials" = clear username + clear password + click login + assert error
   - "Verify page elements" = assert each visible element is present

2. Create these types of test cases:
   - **Happy path tests**: Normal successful user flows
   - **Negative tests**: Invalid inputs, empty fields, wrong formats
   - **Validation tests**: Verify all elements are present and visible
   - **Boundary tests**: Max length inputs, special characters

3. Each test case should have 2-8 ordered actions that form a logical sequence.

4. The "actions_sequence" must reference actual webelement_ids and test_action_names from the input.

5. Generate 3-8 test cases depending on the complexity of the screen.

Return ONLY valid JSON in this exact format:
[
  {{
    "test_case_name": "<descriptive name>",
    "description": "<1-2 sentence description of what this test validates>",
    "test_case_url": "{screen_url}",
    "category": "<functional|negative|validation|boundary>",
    "actions_sequence": [
      {{
        "webelement_id": "<from input>",
        "test_action_name": "<from input actions>",
        "order": 1
      }}
    ]
  }}
]
"""

        try:
            content = self._invoke_with_fallback(prompt)
            result = self._extract_json(content)
            if result and isinstance(result, list):
                logger.info("AI generated %d test cases", len(result))
                return result
            logger.warning("AI returned no valid test cases. Raw: %s", content[:500])
            return []
        except Exception as e:
            logger.error("AI test case generation error: %s", e, exc_info=True)
            return []

    # ─── Generate Screen Metadata ───────────────────────────────────────

    def generate_screen_metadata(self, url: str) -> Dict[str, str]:
        """Generate a screen name and description from a URL."""
        prompt = f"""Given this URL: {url}

Generate a screen name and description for a test automation project.

Return ONLY valid JSON:
{{
  "screen_name": "<concise name like 'Login Page' or 'User Dashboard'>",
  "screen_description": "<1-2 sentence description of what this screen likely contains>"
}}
"""
        try:
            content = self._invoke_with_fallback(prompt)
            result = self._extract_json(content)
            if result and isinstance(result, dict):
                return result
            return {"screen_name": self._url_to_name(url), "screen_description": f"Screen for {url}"}
        except Exception as e:
            logger.error("Screen metadata generation error: %s", e)
            return {"screen_name": self._url_to_name(url), "screen_description": f"Screen for {url}"}

    # ─── Helpers ────────────────────────────────────────────────────────

    def _summarize_elements(self, elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create a compact summary of web elements for the AI prompt."""
        summaries = []
        for el in elements:
            summary = {
                "webelement_id": el.get("webelement_id", ""),
                "webelement_name": el.get("webelement_name", ""),
                "tag": el.get("tag", el.get("tagName", "")),
                "selector_type": el.get("selector_type", ""),
                "selector_value": el.get("selector_value", ""),
            }
            # Add any useful attributes
            for attr in ["type", "placeholder", "text", "href", "name", "id"]:
                if el.get(attr):
                    summary[attr] = el[attr]
            summaries.append(summary)
        return summaries

    # ─── Element Naming ─────────────────────────────────────────────────

    def generate_element_names(
        self, elements: List[Dict[str, Any]]
    ) -> List[str]:
        """
        Use Gemini to batch-generate clean, descriptive names for scanned
        web elements.  Returns a list of names aligned 1-to-1 with *elements*.
        On any failure the caller should fall back to infer_element_name().
        """
        summaries = []
        for i, el in enumerate(elements):
            summaries.append({
                "index": i,
                "tag": el.get("tagName") or el.get("scanned_tag") or "unknown",
                "type": el.get("type", ""),
                "placeholder": el.get("currentPlaceholder", ""),
                "text": (el.get("currentText") or el.get("text") or "")[:80],
                "name": el.get("name", ""),
                "id": el.get("id", ""),
                "aria_label": el.get("ariaLabel", ""),
                "href": (el.get("href") or "")[:120],
            })

        prompt = f"""You are a QA naming assistant.
Given the following {len(summaries)} web elements, generate a short, clean, human-readable
name for each element that a manual tester would recognise.

Rules:
- Names must be descriptive (e.g. "Email Input", "Login Button", "Remember Me Checkbox").
- Do NOT include CSS selectors, XPaths, or any technical dynamic IDs in the name.
- Each name should be unique within this list.
- Keep names 2-5 words.
- Return ONLY a JSON array of strings, one per element, in the same order.

Elements:
{json.dumps(summaries, indent=2)}

Return ONLY a JSON array of {len(summaries)} strings.
"""

        try:
            content = self._invoke_with_fallback(prompt)
            result = self._extract_json(content)
            if isinstance(result, list) and len(result) == len(elements):
                # Sanitise: ensure every entry is a non-empty string
                names = []
                for n in result:
                    n = str(n).strip() if n else ""
                    names.append(n if n else "")
                return names
            logger.warning(
                "AI element naming returned %s items, expected %d",
                len(result) if isinstance(result, list) else type(result).__name__,
                len(elements),
            )
        except Exception as e:
            logger.error("AI element naming error: %s", e)

        return []  # empty → caller should use fallback

    @staticmethod
    def infer_element_name(el: Dict[str, Any], index: int) -> str:
        """
        Derive a clean, human-readable element name from its attributes
        without using selectors or XPaths.
        """
        tag = (el.get("tagName") or el.get("scanned_tag") or "element").lower()

        # Priority list of attributes that can provide a meaningful label
        label_candidates = [
            el.get("ariaLabel", ""),
            el.get("currentPlaceholder", ""),
            (el.get("currentText") or el.get("text") or "")[:60],
            el.get("name", ""),
        ]

        label = ""
        for candidate in label_candidates:
            candidate = str(candidate).strip()
            # Skip if it looks like a selector or is too short
            if candidate and len(candidate) > 1 and not candidate.startswith(("//", "(", ".", "#")):
                label = candidate
                break

        # Build a human-friendly tag suffix
        tag_suffix_map = {
            "input": "Input",
            "button": "Button",
            "a": "Link",
            "select": "Dropdown",
            "textarea": "Textarea",
            "img": "Image",
            "checkbox": "Checkbox",
            "radio": "Radio Button",
        }
        input_type = (el.get("type") or "").lower()
        if tag == "input" and input_type in ("checkbox", "radio"):
            suffix = tag_suffix_map.get(input_type, "Input")
        elif tag == "input" and input_type == "submit":
            suffix = "Submit Button"
        else:
            suffix = tag_suffix_map.get(tag, tag.title())

        if label:
            # Capitalise first letter of the label
            label = label[0].upper() + label[1:] if len(label) > 1 else label.upper()
            return f"{label} {suffix}"

        # Last resort: use id if it looks clean (no long hashes)
        el_id = el.get("id", "")
        if el_id and len(el_id) < 30 and not el_id.startswith(":"):
            clean_id = el_id.replace("-", " ").replace("_", " ").title()
            return f"{clean_id} {suffix}"

        return f"{suffix} {index + 1}"

    @staticmethod
    def _url_to_name(url: str) -> str:
        """Convert a URL to a human-readable screen name."""
        from urllib.parse import urlparse
        parsed = urlparse(url)
        path = parsed.path.strip("/")
        if not path:
            return f"{parsed.hostname} Home"
        segments = path.split("/")
        name = " ".join(s.replace("-", " ").replace("_", " ").title() for s in segments[-2:])
        return name or f"{parsed.hostname} Page"
