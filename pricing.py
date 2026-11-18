class PricingPlan:
    """A pricing plan that converts token usage into a cost.

    A plan is created independently and passed into models, so one plan
    can be shared by many models (aggregation).

    Attributes:
        plan_name: The display name of the plan, e.g. "Standard".
        price_per_1000_tokens: The price charged per 1000 tokens.
    """

    def __init__(self, plan_name: str, price_per_1000_tokens: float) -> None:
        """Initialize the pricing plan.

        Args:
            plan_name: The display name of the plan.
            price_per_1000_tokens: The price charged per 1000 tokens.
        """
        self.plan_name = plan_name
        self.price_per_1000_tokens = price_per_1000_tokens

    def calculate_cost(self, tokens: int) -> float:
        """Calculate the cost of a number of tokens.

        Args:
            tokens: The number of tokens used.

        Returns:
            The cost, computed as tokens / 1000 * price_per_1000_tokens.
        """
        return (tokens / 1000) * self.price_per_1000_tokens
