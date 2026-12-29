from collections import deque


class StateManager:
    """Manages fixed-size slot allocation for hybrid linear-attention states (GDN + Conv1d)."""

    def __init__(self, num_slots: int):
        assert num_slots > 0, "num_slots must be positive"
        self.num_slots = num_slots
        self.free_slots: deque[int] = deque(range(num_slots))
        self.seq_to_slot: dict[int, int] = {}

    @property
    def num_free_slots(self) -> int:
        return len(self.free_slots)

    @property
    def num_used_slots(self) -> int:
        return len(self.seq_to_slot)

    def has_slot(self, seq_id: int) -> bool:
        return seq_id in self.seq_to_slot

    def can_allocate(self, num_needed: int = 1) -> bool:
        return len(self.free_slots) >= num_needed

    def allocate(self, seq_id: int) -> int:
        if seq_id in self.seq_to_slot:
            return self.seq_to_slot[seq_id]
        assert self.free_slots, "No free hybrid state slots available"
        slot = self.free_slots.popleft()
        self.seq_to_slot[seq_id] = slot
        return slot

    def get_slot(self, seq_id: int) -> int:
        return self.seq_to_slot[seq_id]

    def free(self, seq_id: int) -> None:
        slot = self.seq_to_slot.pop(seq_id, None)
        if slot is not None:
            self.free_slots.append(slot)
