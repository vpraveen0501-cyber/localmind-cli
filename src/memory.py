import json
import datetime
import collections

class ConversationMemory:
    def __init__(self, capacity=50):
        self.history = collections.deque(maxlen=capacity)

    def add_turn(self, role, content):
        """
        role: 'user' or 'assistant'
        content: The message text
        """
        timestamp = datetime.datetime.now().isoformat()
        self.history.append({
            "role": role, 
            "content": content,
            "timestamp": timestamp
        })

    def get_history(self):
        return list(self.history)

    def format_for_prompt(self):
        formatted = ""
        for turn in self.history:
            role = "User" if turn["role"] == "user" else "Assistant"
            formatted += f"{role}: {turn['content']}\n"
        return formatted

    def save(self, file_path):
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.get_history(), f, indent=4)
