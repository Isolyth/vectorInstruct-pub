"""ShareGPT/TULU-3 format dataset processing."""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizer
from datasets import load_dataset


@dataclass
class ProcessedExample:
    """A processed training example."""
    input_ids: List[int]
    attention_mask: List[int]
    labels: List[int]


class ShareGPTProcessor:
    """Process ShareGPT/TULU-3 format conversations into training examples.

    Converts conversations to a simplified format:
        user: <message>
        assistant: <response><eos>

    Handles sliding window for long conversations.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_seq_length: int = 2048,
        sliding_window_overlap: float = 0.1,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.sliding_window_overlap = sliding_window_overlap

        # Ensure we have pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def format_conversation(self, messages: List[Dict[str, str]]) -> str:
        """Format messages into simplified chat format.

        Args:
            messages: List of {"role": "user"|"assistant", "content": "..."}

        Returns:
            Formatted string with user:/assistant: prefixes
        """
        formatted_parts = []

        for msg in messages:
            role = msg.get("role", "").lower()
            content = msg.get("content", "").strip()

            if role == "user":
                formatted_parts.append(f"user: {content}")
            elif role == "assistant":
                # Add EOS token after assistant response
                formatted_parts.append(
                    f"assistant: {content}{self.tokenizer.eos_token}"
                )
            elif role == "system":
                # Prepend system message at the start
                formatted_parts.insert(0, f"system: {content}")

        return "\n".join(formatted_parts)

    def find_assistant_spans(
        self,
        text: str,
        input_ids: List[int],
    ) -> List[tuple]:
        """Find token spans corresponding to assistant responses.

        Returns list of (start_idx, end_idx) tuples for assistant content.
        """
        spans = []

        # Tokenize markers
        assistant_marker = "assistant: "
        user_marker = "user: "

        # Find all assistant response positions in text
        pos = 0
        while True:
            assistant_start = text.find(assistant_marker, pos)
            if assistant_start == -1:
                break

            content_start = assistant_start + len(assistant_marker)

            # Find end of this assistant response (next user: or end of text)
            next_user = text.find(user_marker, content_start)
            if next_user == -1:
                content_end = len(text)
            else:
                # Go back to find the newline before "user:"
                content_end = next_user
                while content_end > content_start and text[content_end - 1] in "\n\r":
                    content_end -= 1

            spans.append((content_start, content_end))
            pos = content_end

        # Convert character spans to token spans
        # This is approximate - we tokenize prefix and find offset
        token_spans = []
        for char_start, char_end in spans:
            # Tokenize up to start and up to end
            prefix_tokens = self.tokenizer.encode(
                text[:char_start], add_special_tokens=False
            )
            full_tokens = self.tokenizer.encode(
                text[:char_end], add_special_tokens=False
            )

            token_start = len(prefix_tokens)
            token_end = len(full_tokens)

            token_spans.append((token_start, token_end))

        return token_spans

    def create_labels(
        self,
        input_ids: List[int],
        assistant_spans: List[tuple],
    ) -> List[int]:
        """Create labels for causal LM training.

        For steering vector training, we train on all tokens since we're
        learning vector directions, not fine-tuning model weights.
        The assistant span detection was unreliable, so we simplify here.

        Args:
            input_ids: Token IDs
            assistant_spans: List of (start, end) token indices (currently unused)

        Returns:
            Labels (copy of input_ids for next-token prediction)
        """
        # Train on all tokens - simpler and works well for steering vectors
        return list(input_ids)

    def process_conversation(
        self,
        messages: List[Dict[str, str]],
    ) -> List[ProcessedExample]:
        """Process a conversation into training examples.

        Handles sliding window for long conversations.

        Args:
            messages: List of message dicts with role and content

        Returns:
            List of ProcessedExample (multiple if sliding window needed)
        """
        # Format to simplified chat format
        formatted = self.format_conversation(messages)

        # Tokenize
        tokens = self.tokenizer.encode(formatted, add_special_tokens=False)

        # Find assistant spans
        assistant_spans = self.find_assistant_spans(formatted, tokens)

        examples = []

        if len(tokens) <= self.max_seq_length:
            # Fits in one example
            labels = self.create_labels(tokens, assistant_spans)
            examples.append(ProcessedExample(
                input_ids=tokens,
                attention_mask=[1] * len(tokens),
                labels=labels,
            ))
        else:
            # Sliding window
            overlap = int(self.max_seq_length * self.sliding_window_overlap)
            stride = self.max_seq_length - overlap

            for start in range(0, len(tokens), stride):
                end = min(start + self.max_seq_length, len(tokens))
                window_tokens = tokens[start:end]

                # Adjust spans for this window
                window_spans = []
                for span_start, span_end in assistant_spans:
                    # Convert to window-relative indices
                    rel_start = span_start - start
                    rel_end = span_end - start

                    # Check if span overlaps with window
                    if rel_end > 0 and rel_start < len(window_tokens):
                        window_spans.append((
                            max(0, rel_start),
                            min(len(window_tokens), rel_end),
                        ))

                labels = self.create_labels(window_tokens, window_spans)

                examples.append(ProcessedExample(
                    input_ids=window_tokens,
                    attention_mask=[1] * len(window_tokens),
                    labels=labels,
                ))

                if end >= len(tokens):
                    break

        return examples


class ShareGPTDataset(Dataset):
    """PyTorch Dataset for ShareGPT format data."""

    def __init__(
        self,
        examples: List[ProcessedExample],
    ):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        return {
            "input_ids": torch.tensor(ex.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(ex.attention_mask, dtype=torch.long),
            "labels": torch.tensor(ex.labels, dtype=torch.long),
        }


class DataCollator:
    """Collate function for batching examples with padding."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 2048,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        # Find max length in batch
        max_len = min(
            max(len(f["input_ids"]) for f in features),
            self.max_length,
        )

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            input_ids = f["input_ids"][:max_len]
            attention_mask = f["attention_mask"][:max_len]
            labels = f["labels"][:max_len]

            # Pad to max_len
            pad_len = max_len - len(input_ids)
            if pad_len > 0:
                input_ids = torch.cat([
                    input_ids,
                    torch.full((pad_len,), self.pad_token_id, dtype=torch.long),
                ])
                attention_mask = torch.cat([
                    attention_mask,
                    torch.zeros(pad_len, dtype=torch.long),
                ])
                labels = torch.cat([
                    labels,
                    torch.full((pad_len,), -100, dtype=torch.long),
                ])

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)

        return {
            "input_ids": torch.stack(batch_input_ids),
            "attention_mask": torch.stack(batch_attention_mask),
            "labels": torch.stack(batch_labels),
        }


def create_dataloader(
    dataset_name: str,
    tokenizer: PreTrainedTokenizer,
    max_seq_length: int = 2048,
    batch_size: int = 4,
    split: str = "train",
    num_workers: int = 0,
    sliding_window_overlap: float = 0.1,
    max_samples: Optional[int] = None,
    shuffle: bool = False,
    seed: int = 42,
) -> DataLoader:
    """Create a DataLoader for ShareGPT format datasets.

    Args:
        dataset_name: HuggingFace dataset name (e.g., "allenai/tulu-3-sft-mixture")
        tokenizer: Tokenizer to use
        max_seq_length: Maximum sequence length
        batch_size: Batch size
        split: Dataset split to use
        num_workers: Number of data loading workers
        sliding_window_overlap: Overlap ratio for sliding window
        max_samples: Maximum number of samples to use (for debugging)
        shuffle: Shuffle dataset before selecting max_samples
        seed: Random seed for shuffling

    Returns:
        DataLoader ready for training
    """
    # Load dataset
    print(f"Loading dataset: {dataset_name}")
    raw_dataset = load_dataset(dataset_name, split=split)

    # Shuffle before selecting samples if requested
    if shuffle:
        print(f"Shuffling dataset with seed={seed}")
        raw_dataset = raw_dataset.shuffle(seed=seed)

    if max_samples is not None:
        raw_dataset = raw_dataset.select(range(min(max_samples, len(raw_dataset))))

    # Create processor
    processor = ShareGPTProcessor(
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
        sliding_window_overlap=sliding_window_overlap,
    )

    # Process all examples with progress bar
    from tqdm import tqdm
    print("Processing conversations...")
    all_examples = []
    for item in tqdm(raw_dataset, desc="Processing", unit="conv"):
        messages = item.get("messages", [])
        if messages:
            examples = processor.process_conversation(messages)
            all_examples.extend(examples)

    print(f"Created {len(all_examples)} training examples from {len(raw_dataset)} conversations")

    # Create dataset and dataloader
    dataset = ShareGPTDataset(all_examples)
    collator = DataCollator(tokenizer, max_seq_length)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=True,
    )
