"""Evaluation utilities for steering vectors."""

from typing import Optional, List


class SteeringVectorEvaluator:
    """Evaluator for testing steering vectors with generation (PyTorch)."""

    def __init__(
        self,
        model_name: str,
        vectors_path: str,
        device: str = "cuda",
    ):
        self.model_name = model_name
        self.vectors_path = vectors_path
        self.device = device

        from .backends import TorchCUDABackend
        self.backend = TorchCUDABackend()
        self.model = None
        self.tokenizer = None
        self.steering_vectors = None
        self.hook_manager = None

    def setup(self) -> None:
        """Load model, tokenizer, and steering vectors."""
        import torch
        from .models import detect_architecture, SteeringHookManager
        from .export import load_steering_vectors

        print(f"Loading model: {self.model_name}")
        self.model = self.backend.load_model(
            self.model_name,
            torch_dtype="bfloat16",
            device_map="auto",
        )
        self.model.eval()

        # Compile model for faster inference
        print("Compiling model with torch.compile()...")
        self.model = torch.compile(self.model)

        self.tokenizer = self.backend.load_tokenizer(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Loading steering vectors: {self.vectors_path}")
        self.steering_vectors, metadata = load_steering_vectors(
            self.vectors_path,
            device=self.device,
        )
        self.steering_vectors.eval()

        # Detect architecture and setup hooks
        arch_info = detect_architecture(self.model)
        self.hook_manager = SteeringHookManager(
            self.model,
            self.steering_vectors,
            arch_info,
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_steering: bool = True,
        history: Optional[List[dict]] = None,
    ) -> str:
        """Generate text with optional steering vectors."""
        import torch

        # Format prompt with history
        formatted = ""
        if history:
            for msg in history:
                formatted += f"{msg['role']}: {msg['content']}\n"
        formatted += f"user: {prompt}\nassistant:"

        # Tokenize
        inputs = self.tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=True,
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # Generate with or without steering
        if use_steering:
            self.hook_manager.register_hooks()

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
        finally:
            if use_steering:
                self.hook_manager.remove_hooks()

        # Decode
        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        return generated.strip()

    def compare(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
    ) -> dict:
        """Compare generation with and without steering."""
        without = self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            use_steering=False,
        )

        with_steering = self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            use_steering=True,
        )

        return {
            "prompt": prompt,
            "without_steering": without,
            "with_steering": with_steering,
        }

    def interactive(self) -> None:
        """Run interactive evaluation loop with conversation history."""
        print("\n" + "=" * 60)
        print("Interactive Steering Vector Evaluation")
        print("=" * 60)
        print("Commands:")
        print("  /compare    - Compare with/without steering (no history)")
        print("  /toggle     - Toggle steering on/off")
        print("  /multiplier - Set vector multiplier (e.g., /multiplier 0.5)")
        print("  /clear      - Clear conversation history")
        print("  /quit       - Exit")
        print("=" * 60)

        use_steering = True
        multiplier = 1.0
        history: List[dict] = []

        while True:
            try:
                prompt = input(f"\n[steering={'on' if use_steering else 'off'}, mult={multiplier}x, msgs={len(history)}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting...")
                break

            if not prompt:
                continue

            if prompt.lower() == "/quit":
                break
            elif prompt.lower() == "/toggle":
                use_steering = not use_steering
                print(f"Steering {'enabled' if use_steering else 'disabled'}")
                continue
            elif prompt.lower() == "/clear":
                history = []
                print("Conversation history cleared")
                continue
            elif prompt.lower().startswith("/multiplier"):
                parts = prompt.split()
                if len(parts) == 2:
                    try:
                        multiplier = float(parts[1])
                        self.hook_manager.set_multiplier(multiplier)
                        print(f"Multiplier set to {multiplier}x")
                    except ValueError:
                        print("Invalid multiplier value. Usage: /multiplier <number>")
                else:
                    print(f"Current multiplier: {multiplier}x")
                continue
            elif prompt.lower() == "/compare":
                cmp_prompt = input("Enter prompt to compare: ").strip()
                if cmp_prompt:
                    result = self.compare(cmp_prompt)
                    print("\n--- Without Steering ---")
                    print(result["without_steering"])
                    print("\n--- With Steering ---")
                    print(result["with_steering"])
                continue

            response = self.generate(prompt, use_steering=use_steering, history=history)
            print(f"\n{response}")

            # Add to history
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": response})

    def cleanup(self) -> None:
        """Cleanup resources."""
        if self.hook_manager:
            self.hook_manager.remove_hooks()


class MLXSteeringVectorEvaluator:
    """Evaluator for testing steering vectors with generation (MLX)."""

    def __init__(
        self,
        model_name: str,
        vectors_path: str,
    ):
        self.model_name = model_name
        self.vectors_path = vectors_path
        self.model = None
        self.tokenizer = None
        self.steering_vectors = None
        self.vector_manager = None

    def setup(self) -> None:
        """Load model, tokenizer, and steering vectors."""
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from .backends.mlx_backend import MLXSteeringVectorManager
        from safetensors import safe_open

        print(f"Loading model: {self.model_name}")
        self.model, self.tokenizer = mlx_load(self.model_name)

        print(f"Loading steering vectors: {self.vectors_path}")
        # Load vectors as MLX arrays
        tensors = []
        with safe_open(self.vectors_path, framework="numpy") as f:
            self.metadata = f.metadata() or {}
            keys = sorted(f.keys(), key=lambda k: int(k.split('.')[-1]) if k.split('.')[-1].isdigit() else 0)
            for key in keys:
                tensors.append(mx.array(f.get_tensor(key)))
        self.steering_vectors = tensors

        # Setup vector manager for layer wrapping
        self.vector_manager = MLXSteeringVectorManager(
            self.model,
            self.steering_vectors,
            layers_attr="model.layers",
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_steering: bool = True,
        history: Optional[List[dict]] = None,
    ) -> str:
        """Generate text with optional steering vectors."""
        from mlx_lm import generate as mlx_generate

        # Format prompt with history
        formatted = ""
        if history:
            for msg in history:
                formatted += f"{msg['role']}: {msg['content']}\n"
        formatted += f"user: {prompt}\nassistant:"

        # Wrap layers if using steering
        if use_steering:
            self.vector_manager.wrap_layers()

        try:
            response = mlx_generate(
                self.model,
                self.tokenizer,
                prompt=formatted,
                max_tokens=max_new_tokens,
                temp=temperature,
                top_p=top_p,
                verbose=False,
            )
        finally:
            if use_steering:
                self.vector_manager.unwrap_layers()

        return response.strip()

    def compare(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
    ) -> dict:
        """Compare generation with and without steering."""
        without = self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            use_steering=False,
        )

        with_steering = self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            use_steering=True,
        )

        return {
            "prompt": prompt,
            "without_steering": without,
            "with_steering": with_steering,
        }

    def interactive(self) -> None:
        """Run interactive evaluation loop with conversation history."""
        print("\n" + "=" * 60)
        print("Interactive Steering Vector Evaluation")
        print("=" * 60)
        print("Commands:")
        print("  /compare    - Compare with/without steering (no history)")
        print("  /toggle     - Toggle steering on/off")
        print("  /multiplier - Set vector multiplier (e.g., /multiplier 0.5)")
        print("  /clear      - Clear conversation history")
        print("  /quit       - Exit")
        print("=" * 60)

        use_steering = True
        multiplier = 1.0
        history: List[dict] = []

        while True:
            try:
                prompt = input(f"\n[steering={'on' if use_steering else 'off'}, mult={multiplier}x, msgs={len(history)}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting...")
                break

            if not prompt:
                continue

            if prompt.lower() == "/quit":
                break
            elif prompt.lower() == "/toggle":
                use_steering = not use_steering
                print(f"Steering {'enabled' if use_steering else 'disabled'}")
                continue
            elif prompt.lower() == "/clear":
                history = []
                print("Conversation history cleared")
                continue
            elif prompt.lower().startswith("/multiplier"):
                parts = prompt.split()
                if len(parts) == 2:
                    try:
                        multiplier = float(parts[1])
                        self.vector_manager.set_multiplier(multiplier)
                        print(f"Multiplier set to {multiplier}x")
                    except ValueError:
                        print("Invalid multiplier value. Usage: /multiplier <number>")
                else:
                    print(f"Current multiplier: {multiplier}x")
                continue
            elif prompt.lower() == "/compare":
                cmp_prompt = input("Enter prompt to compare: ").strip()
                if cmp_prompt:
                    result = self.compare(cmp_prompt)
                    print("\n--- Without Steering ---")
                    print(result["without_steering"])
                    print("\n--- With Steering ---")
                    print(result["with_steering"])
                continue

            response = self.generate(prompt, use_steering=use_steering, history=history)
            print(f"\n{response}")

            # Add to history
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": response})

    def cleanup(self) -> None:
        """Cleanup resources."""
        if self.vector_manager:
            self.vector_manager.unwrap_layers()


class DualVectorEvaluator:
    """Evaluator for comparing two sets of steering vectors side-by-side (PyTorch)."""

    def __init__(
        self,
        model_name: str,
        vectors_path_a: str,
        vectors_path_b: str,
        label_a: str = "A",
        label_b: str = "B",
        device: str = "cuda",
    ):
        self.model_name = model_name
        self.vectors_path_a = vectors_path_a
        self.vectors_path_b = vectors_path_b
        self.label_a = label_a
        self.label_b = label_b
        self.device = device

        from .backends import TorchCUDABackend
        self.backend = TorchCUDABackend()
        self.model = None
        self.tokenizer = None
        self.steering_vectors_a = None
        self.steering_vectors_b = None
        self.hook_manager_a = None
        self.hook_manager_b = None

    def setup(self) -> None:
        """Load model, tokenizer, and both sets of steering vectors."""
        import torch
        from .models import detect_architecture, SteeringHookManager
        from .export import load_steering_vectors

        print(f"Loading model: {self.model_name}")
        self.model = self.backend.load_model(
            self.model_name,
            torch_dtype="bfloat16",
            device_map="auto",
        )
        self.model.eval()

        print("Compiling model with torch.compile()...")
        self.model = torch.compile(self.model)

        self.tokenizer = self.backend.load_tokenizer(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load first set of vectors
        print(f"Loading steering vectors [{self.label_a}]: {self.vectors_path_a}")
        self.steering_vectors_a, _ = load_steering_vectors(
            self.vectors_path_a,
            device=self.device,
        )
        self.steering_vectors_a.eval()

        # Load second set of vectors
        print(f"Loading steering vectors [{self.label_b}]: {self.vectors_path_b}")
        self.steering_vectors_b, _ = load_steering_vectors(
            self.vectors_path_b,
            device=self.device,
        )
        self.steering_vectors_b.eval()

        # Detect architecture and setup hook managers for both
        arch_info = detect_architecture(self.model)
        self.hook_manager_a = SteeringHookManager(
            self.model,
            self.steering_vectors_a,
            arch_info,
        )
        self.hook_manager_b = SteeringHookManager(
            self.model,
            self.steering_vectors_b,
            arch_info,
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_vectors: str = "a",  # "a", "b", or "none"
        history: Optional[List[dict]] = None,
    ) -> str:
        """Generate text with specified vector set."""
        import torch

        # Format prompt with history
        formatted = ""
        if history:
            for msg in history:
                formatted += f"{msg['role']}: {msg['content']}\n"
        formatted += f"user: {prompt}\nassistant:"

        # Tokenize
        inputs = self.tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=True,
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # Register appropriate hooks
        if use_vectors == "a":
            self.hook_manager_a.register_hooks()
        elif use_vectors == "b":
            self.hook_manager_b.register_hooks()

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
        finally:
            if use_vectors == "a":
                self.hook_manager_a.remove_hooks()
            elif use_vectors == "b":
                self.hook_manager_b.remove_hooks()

        # Decode
        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        return generated.strip()

    def generate_both(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        history: Optional[List[dict]] = None,
    ) -> tuple:
        """Generate text with both vector sets."""
        response_a = self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            use_vectors="a",
            history=history,
        )
        response_b = self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            use_vectors="b",
            history=history,
        )
        return response_a, response_b

    def _print_side_by_side(self, text_a: str, text_b: str, width: int = 80) -> None:
        """Print two texts side by side."""
        import textwrap

        col_width = (width - 3) // 2  # 3 for " | " separator

        lines_a = []
        lines_b = []

        for para in text_a.split('\n'):
            if para:
                lines_a.extend(textwrap.wrap(para, col_width) or [''])
            else:
                lines_a.append('')

        for para in text_b.split('\n'):
            if para:
                lines_b.extend(textwrap.wrap(para, col_width) or [''])
            else:
                lines_b.append('')

        max_lines = max(len(lines_a), len(lines_b))
        lines_a.extend([''] * (max_lines - len(lines_a)))
        lines_b.extend([''] * (max_lines - len(lines_b)))

        # Print header
        header_a = f"[{self.label_a}]".center(col_width)
        header_b = f"[{self.label_b}]".center(col_width)
        print(f"\n{header_a} | {header_b}")
        print("-" * col_width + "-+-" + "-" * col_width)

        for line_a, line_b in zip(lines_a, lines_b):
            print(f"{line_a:<{col_width}} | {line_b:<{col_width}}")

    def interactive(self) -> None:
        """Run interactive evaluation loop with side-by-side comparison."""
        print("\n" + "=" * 80)
        print("Dual Steering Vector Comparison")
        print("=" * 80)
        print(f"  [{self.label_a}]: {self.vectors_path_a}")
        print(f"  [{self.label_b}]: {self.vectors_path_b}")
        print("=" * 80)
        print("Commands:")
        print("  /a          - Use only vector A (no comparison)")
        print("  /b          - Use only vector B (no comparison)")
        print("  /both       - Use both vectors (side-by-side, default)")
        print("  /multiplier - Set multiplier (e.g., /multiplier a 0.5)")
        print("  /clear      - Clear conversation history")
        print("  /quit       - Exit")
        print("=" * 80)

        mode = "both"  # "a", "b", or "both"
        multiplier_a = 1.0
        multiplier_b = 1.0
        history: List[dict] = []

        while True:
            try:
                status = f"mode={mode}, mult_a={multiplier_a}x, mult_b={multiplier_b}x, msgs={len(history)}"
                prompt = input(f"\n[{status}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting...")
                break

            if not prompt:
                continue

            if prompt.lower() == "/quit":
                break
            elif prompt.lower() == "/a":
                mode = "a"
                print(f"Switched to [{self.label_a}] only mode")
                continue
            elif prompt.lower() == "/b":
                mode = "b"
                print(f"Switched to [{self.label_b}] only mode")
                continue
            elif prompt.lower() == "/both":
                mode = "both"
                print("Switched to side-by-side comparison mode")
                continue
            elif prompt.lower() == "/clear":
                history = []
                print("Conversation history cleared")
                continue
            elif prompt.lower().startswith("/multiplier"):
                parts = prompt.split()
                if len(parts) == 3:
                    try:
                        target = parts[1].lower()
                        value = float(parts[2])
                        if target == "a":
                            multiplier_a = value
                            self.hook_manager_a.set_multiplier(value)
                            print(f"[{self.label_a}] multiplier set to {value}x")
                        elif target == "b":
                            multiplier_b = value
                            self.hook_manager_b.set_multiplier(value)
                            print(f"[{self.label_b}] multiplier set to {value}x")
                        else:
                            print("Usage: /multiplier <a|b> <value>")
                    except ValueError:
                        print("Usage: /multiplier <a|b> <value>")
                else:
                    print(f"Current multipliers: [{self.label_a}]={multiplier_a}x, [{self.label_b}]={multiplier_b}x")
                continue

            # Generate response(s)
            if mode == "both":
                response_a, response_b = self.generate_both(prompt, history=history)
                self._print_side_by_side(response_a, response_b)
                # For history, we'll use response_a as the canonical response
                response = response_a
            else:
                response = self.generate(prompt, use_vectors=mode, history=history)
                print(f"\n[{self.label_a if mode == 'a' else self.label_b}]:")
                print(response)

            # Add to history
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": response})

    def cleanup(self) -> None:
        """Cleanup resources."""
        if self.hook_manager_a:
            self.hook_manager_a.remove_hooks()
        if self.hook_manager_b:
            self.hook_manager_b.remove_hooks()


class MLXDualVectorEvaluator:
    """Evaluator for comparing two sets of steering vectors side-by-side (MLX)."""

    def __init__(
        self,
        model_name: str,
        vectors_path_a: str,
        vectors_path_b: str,
        label_a: str = "A",
        label_b: str = "B",
    ):
        self.model_name = model_name
        self.vectors_path_a = vectors_path_a
        self.vectors_path_b = vectors_path_b
        self.label_a = label_a
        self.label_b = label_b
        self.model = None
        self.tokenizer = None
        self.steering_vectors_a = None
        self.steering_vectors_b = None
        self.vector_manager_a = None
        self.vector_manager_b = None

    def setup(self) -> None:
        """Load model, tokenizer, and both sets of steering vectors."""
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from .backends.mlx_backend import MLXSteeringVectorManager
        from safetensors import safe_open

        print(f"Loading model: {self.model_name}")
        self.model, self.tokenizer = mlx_load(self.model_name)

        # Load first set of vectors
        print(f"Loading steering vectors [{self.label_a}]: {self.vectors_path_a}")
        tensors_a = []
        with safe_open(self.vectors_path_a, framework="numpy") as f:
            keys = sorted(f.keys(), key=lambda k: int(k.split('.')[-1]) if k.split('.')[-1].isdigit() else 0)
            for key in keys:
                tensors_a.append(mx.array(f.get_tensor(key)))
        self.steering_vectors_a = tensors_a

        # Load second set of vectors
        print(f"Loading steering vectors [{self.label_b}]: {self.vectors_path_b}")
        tensors_b = []
        with safe_open(self.vectors_path_b, framework="numpy") as f:
            keys = sorted(f.keys(), key=lambda k: int(k.split('.')[-1]) if k.split('.')[-1].isdigit() else 0)
            for key in keys:
                tensors_b.append(mx.array(f.get_tensor(key)))
        self.steering_vectors_b = tensors_b

        # Setup vector managers for both
        self.vector_manager_a = MLXSteeringVectorManager(
            self.model,
            self.steering_vectors_a,
            layers_attr="model.layers",
        )
        self.vector_manager_b = MLXSteeringVectorManager(
            self.model,
            self.steering_vectors_b,
            layers_attr="model.layers",
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_vectors: str = "a",  # "a", "b", or "none"
        history: Optional[List[dict]] = None,
    ) -> str:
        """Generate text with specified vector set."""
        from mlx_lm import generate as mlx_generate

        # Format prompt with history
        formatted = ""
        if history:
            for msg in history:
                formatted += f"{msg['role']}: {msg['content']}\n"
        formatted += f"user: {prompt}\nassistant:"

        # Wrap layers with appropriate vectors
        if use_vectors == "a":
            self.vector_manager_a.wrap_layers()
        elif use_vectors == "b":
            self.vector_manager_b.wrap_layers()

        try:
            response = mlx_generate(
                self.model,
                self.tokenizer,
                prompt=formatted,
                max_tokens=max_new_tokens,
                temp=temperature,
                top_p=top_p,
                verbose=False,
            )
        finally:
            if use_vectors == "a":
                self.vector_manager_a.unwrap_layers()
            elif use_vectors == "b":
                self.vector_manager_b.unwrap_layers()

        return response.strip()

    def generate_both(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        history: Optional[List[dict]] = None,
    ) -> tuple:
        """Generate text with both vector sets."""
        response_a = self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            use_vectors="a",
            history=history,
        )
        response_b = self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            use_vectors="b",
            history=history,
        )
        return response_a, response_b

    def _print_side_by_side(self, text_a: str, text_b: str, width: int = 80) -> None:
        """Print two texts side by side."""
        import textwrap

        col_width = (width - 3) // 2

        lines_a = []
        lines_b = []

        for para in text_a.split('\n'):
            if para:
                lines_a.extend(textwrap.wrap(para, col_width) or [''])
            else:
                lines_a.append('')

        for para in text_b.split('\n'):
            if para:
                lines_b.extend(textwrap.wrap(para, col_width) or [''])
            else:
                lines_b.append('')

        max_lines = max(len(lines_a), len(lines_b))
        lines_a.extend([''] * (max_lines - len(lines_a)))
        lines_b.extend([''] * (max_lines - len(lines_b)))

        header_a = f"[{self.label_a}]".center(col_width)
        header_b = f"[{self.label_b}]".center(col_width)
        print(f"\n{header_a} | {header_b}")
        print("-" * col_width + "-+-" + "-" * col_width)

        for line_a, line_b in zip(lines_a, lines_b):
            print(f"{line_a:<{col_width}} | {line_b:<{col_width}}")

    def interactive(self) -> None:
        """Run interactive evaluation loop with side-by-side comparison."""
        print("\n" + "=" * 80)
        print("Dual Steering Vector Comparison")
        print("=" * 80)
        print(f"  [{self.label_a}]: {self.vectors_path_a}")
        print(f"  [{self.label_b}]: {self.vectors_path_b}")
        print("=" * 80)
        print("Commands:")
        print("  /a          - Use only vector A (no comparison)")
        print("  /b          - Use only vector B (no comparison)")
        print("  /both       - Use both vectors (side-by-side, default)")
        print("  /multiplier - Set multiplier (e.g., /multiplier a 0.5)")
        print("  /clear      - Clear conversation history")
        print("  /quit       - Exit")
        print("=" * 80)

        mode = "both"
        multiplier_a = 1.0
        multiplier_b = 1.0
        history: List[dict] = []

        while True:
            try:
                status = f"mode={mode}, mult_a={multiplier_a}x, mult_b={multiplier_b}x, msgs={len(history)}"
                prompt = input(f"\n[{status}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting...")
                break

            if not prompt:
                continue

            if prompt.lower() == "/quit":
                break
            elif prompt.lower() == "/a":
                mode = "a"
                print(f"Switched to [{self.label_a}] only mode")
                continue
            elif prompt.lower() == "/b":
                mode = "b"
                print(f"Switched to [{self.label_b}] only mode")
                continue
            elif prompt.lower() == "/both":
                mode = "both"
                print("Switched to side-by-side comparison mode")
                continue
            elif prompt.lower() == "/clear":
                history = []
                print("Conversation history cleared")
                continue
            elif prompt.lower().startswith("/multiplier"):
                parts = prompt.split()
                if len(parts) == 3:
                    try:
                        target = parts[1].lower()
                        value = float(parts[2])
                        if target == "a":
                            multiplier_a = value
                            self.vector_manager_a.set_multiplier(value)
                            print(f"[{self.label_a}] multiplier set to {value}x")
                        elif target == "b":
                            multiplier_b = value
                            self.vector_manager_b.set_multiplier(value)
                            print(f"[{self.label_b}] multiplier set to {value}x")
                        else:
                            print("Usage: /multiplier <a|b> <value>")
                    except ValueError:
                        print("Usage: /multiplier <a|b> <value>")
                else:
                    print(f"Current multipliers: [{self.label_a}]={multiplier_a}x, [{self.label_b}]={multiplier_b}x")
                continue

            # Generate response(s)
            if mode == "both":
                response_a, response_b = self.generate_both(prompt, history=history)
                self._print_side_by_side(response_a, response_b)
                response = response_a
            else:
                response = self.generate(prompt, use_vectors=mode, history=history)
                print(f"\n[{self.label_a if mode == 'a' else self.label_b}]:")
                print(response)

            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": response})

    def cleanup(self) -> None:
        """Cleanup resources."""
        if self.vector_manager_a:
            self.vector_manager_a.unwrap_layers()
        if self.vector_manager_b:
            self.vector_manager_b.unwrap_layers()


def evaluate(
    model_name: str,
    vectors_path: str,
    prompt: Optional[str] = None,
    interactive: bool = False,
    backend: str = "torch_cuda",
) -> None:
    """Main evaluation entry point."""
    if backend == "mlx":
        evaluator = MLXSteeringVectorEvaluator(model_name, vectors_path)
    else:
        evaluator = SteeringVectorEvaluator(model_name, vectors_path)

    try:
        evaluator.setup()

        if interactive:
            evaluator.interactive()
        elif prompt:
            result = evaluator.compare(prompt)
            print("\n--- Prompt ---")
            print(result["prompt"])
            print("\n--- Without Steering ---")
            print(result["without_steering"])
            print("\n--- With Steering ---")
            print(result["with_steering"])
        else:
            evaluator.interactive()
    finally:
        evaluator.cleanup()


def evaluate_dual(
    model_name: str,
    vectors_path_a: str,
    vectors_path_b: str,
    label_a: str = "A",
    label_b: str = "B",
    backend: str = "torch_cuda",
) -> None:
    """Dual vector comparison evaluation entry point."""
    if backend == "mlx":
        evaluator = MLXDualVectorEvaluator(
            model_name,
            vectors_path_a,
            vectors_path_b,
            label_a,
            label_b,
        )
    else:
        evaluator = DualVectorEvaluator(
            model_name,
            vectors_path_a,
            vectors_path_b,
            label_a,
            label_b,
        )

    try:
        evaluator.setup()
        evaluator.interactive()
    finally:
        evaluator.cleanup()
