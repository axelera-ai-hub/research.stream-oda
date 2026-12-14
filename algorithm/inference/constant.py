BACKWARD_TASKS = ["EPM", "ASI", "HLD"]

REAL_TIME_TASKS = ["OCR", "ACR", "ATR", "STU", "FPD", "OJR"]

FORWARD_TASKS = ["REC", "SSR", "CRR"]

BR_PROMPT_TEMPLATE = """
Question: {}
Options:
{}

Respond only with the letter corresponding to your chosen option (e.g., A, B, C). 
Do not include any additional text or explanation in your response.
"""

REC_PROMPT_TEMPLATE = """
How many times did activity '{}' occur?
{}. Please respond with only the letter of the correct answer. Update your answer if it becomes different at a later time.
"""

SSR_PROMPT_TEMPLATE = """
{}
Your task is to determine if the man or woman in the video is currently performing this step.
Answer only with “Yes” or “No”.
Do not include any additional text or explanation in your response.
"""

CRR_PROMPT_TEMPLATE = """
You're responsible of answering questions based on the video content. 
The following question are relevant to the latest frames, i.e. the end of the video.
{}
Decide whether existing visual content, especially latest frames, i.e. frames that near the end of the video, provide enough information for answering the question.
Answer only with “Yes” or “No”.
Do not include any additional text or explanation in your response.
"""
