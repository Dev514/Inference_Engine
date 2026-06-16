from typing import List

class SequenceRequest:
    def __init__(self, request_id: int, prompt_tokens: List[int], max_tokens: int = 128, eos_token_id: int = 2):
        self.request_id = request_id
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.eos_token_id = eos_token_id
        self.status = "WAITIING"

        self.generated_tokens: List[int] = []
    
    @property
    def total_length(self) -> int:
        return len(self.prompt_tokens) + len(self.generated_tokens)
    
    @property
    def all_tokens(self) -> List[int]:
        return self.prompt_tokens + self.generated_tokens