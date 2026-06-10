import torch
from typing import List
from model import LlamaModel
import request
from src.config import LlamaConfig
from src.request import SequenceRequest
from src.cache import NaiveKVCache
from src.model import LlamaModel

class SimpleInferenceEngine:
    def __init__(self, config: LlamaConfig, model: LlamaModel, max_batch_size: int = 4):
        self.config = config
        self.model = model.eval()
        self.max_batch_size = max_batch_size

        self.cachke = NaiveKVCache(config, max_batch_size)
        self.waiting_queue: List[SequenceRequest] = []
        self.running_batch: List[SequenceRequest] = [None] * max_batch_size

    def add_request(self, prompt_tokens: List[int], max_tokens: int = 64):
        request_id = len(self.waiting_queue) + sum(1 for r in self.running_batch if r is not None)
        request = SequenceRequest(request_id, prompt_tokens, max_tokens)
        self.waiting_queue.append(request)
    
    def _step(self):
        # 1. Fill empty slots in the running batch
        for i in range(self.max_batch_size):
           if self.running_batch[i] is None and self.waiting_queue:
               new_req = self.waiting_queue.pop(0)
               new_req.status = "RUNNING"
               self.running_batch[i] = new_req

        # 2. Prepare input tensors for the current batch
        active_requests = [i for i, r in enumerate(self.running_batch) if r is not None]
        if not active_requests:
            return False
        
        input_ids_list = []
        position_ids_list = []

        for slot_idx in active_requests:
            req = self.running_batch[slot_idx]
            
            if len(req.generated_tokens) == 0:
                input_ids_list.append(torch.tensor(req.prompt_tokens, device="cuda"))
                position_ids_list.append(torch.arange(len(req.prompt_tokens), device="cuda"))
            else:
                input_ids_list.append(torch.tensor([req.generated_tokens[-1]], device="cuda"))
                position_ids_list.append(torch.tensor([req.total_length - 1], device="cuda"))

        padded_inputs = torch.nn.utils.rnn.pad_sequence(input_ids_list, batch_first=True, padding_value=0)
        
        # 3. Run the model forward pass
        with torch.no_grad():
            logits = self.model(padded_inputs)
        
        # 4. Update requests with generated tokens and manage completion
        for i, req in enumerate(active_requests):
            next_token_id = torch.argmax(logits[i, -1, :]).item()
            req.generated_tokens.append(next_token_id)

            if len(req.generated_tokens) >= req.max_tokens or next_token_id == self.config.eos_token_id:
                print(f"Request {req.request_id} completed with output: {req.generated_tokens}")
                self.running_batch[i] = None
        
        return True
    
    def generate(self):
        print("Starting inference engine...")

        while True:
            has_work = self._step()
            if not has_work:
                break
        
        print("All requests processed. Engine idle.")