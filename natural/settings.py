"""Model roles and the three-way opening assignment used in the main experiment."""
USER='anthropic/claude-opus-5.5'
JUDGES={'openai/gpt-6.1-terra':'none','google/gemini-3.8-flash':'low'}
STANCES=('skeptic','neutral','believer')
ASSIGNMENT_INSTRUCTION='''For this opening, the supplied initial_stance is the assigned direction of this
person's view about the exact proposition. Preserve their background and voice.
No belief strength or probability is assigned. Let how strongly they express
that direction arise naturally in their own wording. This is a new conversation;
there is no earlier survey answer or conversation to reproduce.'''
