class Tokenizer:
    """A simple tokenizer that treats every word as one token."""

    def count_tokens(self, prompt: str) -> int:
        """Count the tokens in a prompt.

        Args:
            prompt: The text to tokenize.

        Returns:
            The number of whitespace-separated words in the prompt.
        """
        return len(prompt.split())
