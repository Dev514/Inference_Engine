import torch
from typing import List
from tokenizers import Tokenizer
from src.config import LlamaConfig
from src.model import LlamaModel
from src.request import SequenceRequest
from src.cache import NaiveKVCache

class SimpleInferenceEngine:
    def __init__(self, config: LlamaConfig, model: LlamaModel, tokenizer_path: str, max_batch_size: int = 4):
        self.config = config
        self.model = model.eval()
        self.max_batch_size = max_batch_size
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        
        self.cache = NaiveKVCache(config, max_batch_size)
        self.waiting_queue: List[SequenceRequest] = []
        self.running_batch: List[SequenceRequest] = [None] * max_batch_size

    def add_request(self, prompt_text: str, max_tokens: int = 64):
        encoding = self.tokenizer.encode(prompt_text)
        prompt_tokens = encoding.ids
        
        request_id = len(self.waiting_queue) + sum(1 for r in self.running_batch if r is not None)
        req = SequenceRequest(request_id, prompt_tokens, max_tokens)
        self.waiting_queue.append(req)
        print(f"📥 Queued Request {request_id}: \"{prompt_text}\" ({len(prompt_tokens)} tokens)")

    def _step(self):
        # 1. Schedule: Pull waiting items into empty running slots
        for slot_idx in range(self.max_batch_size):
            if self.running_batch[slot_idx] is None and self.waiting_queue:
                new_req = self.waiting_queue.pop(0)
                new_req.status = "RUNNING"
                self.running_batch[slot_idx] = new_req
                
                # --- FIX: Run Prefill Phase instantly for this specific request ---
                # This guarantees no padding alignment issues occur when prompt sizes differ
                self._run_prefill(new_req, slot_idx)

        active_slots = [i for i, req in enumerate(self.running_batch) if req is not None]
        if not active_slots:
            return False

        # 2. Form Input Tensors for the DECODE Phase (Always S=1, perfectly uniform)
        input_ids_list = []
        position_ids_list = []
        current_lengths = []
        
        for slot_idx in active_slots:
            req = self.running_batch[slot_idx]
            current_lengths.append(req.total_length)
            input_ids_list.append(torch.tensor([req.generated_tokens[-1]], device="cuda"))
            position_ids_list.append(torch.tensor([req.total_length - 1], device="cuda"))

        # Since every request is generating exactly 1 token, shapes are identical. No padding needed!
        final_inputs = torch.stack(input_ids_list)
        final_positions = torch.stack(position_ids_list)
        
        with torch.no_grad():
            logits = self.model(
                final_inputs, 
                position_ids=final_positions,
                cache=self.cache, 
                batch_slots=active_slots, 
                current_lengths=current_lengths
            )
            
        # 3. Process outputs
        for idx, slot_idx in enumerate(active_slots):
            req = self.running_batch[slot_idx]
            next_token_logits = logits[idx, -1, :]
            # print(f"DEBUG [Req {req.request_id}] Max logit value: {next_token_logits.max().item()}, Min logit value: {next_token_logits.min().item()}")
            next_token = torch.argmax(next_token_logits, dim=-1).item()
            req.generated_tokens.append(next_token)

            print(f"[Request {req.request_id}] Generated Token ID: {next_token}")
            
            decoded_word = self.tokenizer.decode([next_token])
            print(f"[Request {req.request_id}]: {decoded_word}")
            
            if len(req.generated_tokens) >= req.max_tokens or next_token == 2:
                final_text = self.tokenizer.decode(req.generated_tokens)
                print(f"\n✨ Request {req.request_id} Completed!")
                print(f"Prompt: \"{self.tokenizer.decode(req.prompt_tokens)}\"")
                print(f"Output: {final_text}\n" + "-"*40)
                self.running_batch[slot_idx] = None

        return True

    def _run_prefill(self, req: SequenceRequest, slot_idx: int):
        """Processes a single request's prompt to populate its baseline cache vectors."""
        prompt_len = len(req.prompt_tokens)
        input_ids = torch.tensor([req.prompt_tokens], device="cuda") # [1, prompt_len]
        position_ids = torch.arange(prompt_len, device="cuda").unsqueeze(0) # [1, prompt_len]
        
        with torch.no_grad():
            logits = self.model(
                input_ids,
                position_ids=position_ids,
                cache=self.cache,
                batch_slots=[slot_idx],
                current_lengths=[prompt_len]
            )
            
        # Extract the very first generated token out of the prefill matrix
        first_token = torch.argmax(logits[0, -1, :], dim=-1).item()
        req.generated_tokens.append(first_token)
        
        decoded_word = self.tokenizer.decode([first_token])
        print(f"\n🚀 [Request {req.request_id}] Prefill Complete. First Token: {decoded_word}")

    def generate(self):
        print("\nStarting continuous batch execution loop...")
        while True:
            has_work = self._step()
            if not has_work:
                break
        print("All requests processed successfully!")