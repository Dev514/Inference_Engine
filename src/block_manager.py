from typing import List, Dict

class PhysicalBlock:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0

class BlockAllocator:
    def __init__(self, num_blocks:int, block_size:int = 4):
        self.num_blocks = num_blocks
        self.block_size = block_size

        self.free_blocks: List[int] = list(range(num_blocks))

        self.block_tables: Dict[int, List[int]] = {}
    
    def can_allocate(self, num_required_tokens:int) -> bool:
        """Check if there are enough free blocks to accommodate the required tokens."""
        blocks_needed = (num_required_tokens + self.block_size - 1) // self.block_size

        return len(self.free_blocks) >= blocks_needed
    
    def allocate(self, request_id: int, num_tokens: int):
        """Allocate the initial set of scattedred blocks required for the prompt."""
        blocks_needed = (num_tokens + self.block_size - 1) // self.block_size

        allocated_blocks = []
        for _ in range(blocks_needed):
            block_id = self.free_blocks.pop(0) # Grab a free block from the pool
            allocated_blocks.append(block_id)

        self.block_tables[request_id] = allocated_blocks
        return allocated_blocks

    def append_slot(self, request_id: int, current_num_tokens: int) -> int:
        """Called every time whe a new token is generated.
        Allocates new block is completely filled
        """
        
        if current_num_tokens % self.block_size == 0:
            if not self.free_blocks:
                raise RuntimeError("No free blocks available for allocation!")

            new_block_id = self.free_blocks.pop(0)
            self.block_tables[request_id].append(new_block_id)
            return new_block_id
        
        return self.block_tables[request_id][-1] # Return the current block ID for this request
    
    def free(self, request_id: int):
        """When a request finishes, release its blocks back to the free pool."""

        if request_id in self.block_tables:
            # .pop() extracts the list and removes the key from the dictionary permanently
            blocks_to_release = self.block_tables.pop(request_id)
            self.free_blocks.extend(blocks_to_release)  # Recycle them back to the pool
            
            # This print MUST be outside any loops to ensure it only fires once!
            print(f"Memory Manager: Released blocks {blocks_to_release} from Request {request_id}")