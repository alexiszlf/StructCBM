def get_llm_base_url(args):
    """
    Get the base URL for the LLM API based on the model type.

    Args:
        args: Arguments containing the model type.

    Returns:
        str: Base URL for the LLM API.
    """
    if args.llm_model == "deepseek":
        return "https://api.deepseek.com"
    elif args.llm_model == "openai":
        return "https://api.openai.com/v1/completions"
    else:
        raise ValueError(f"Unsupported LLM model: {args.llm_model}")