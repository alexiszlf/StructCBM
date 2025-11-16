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
    elif args.llm_model == "qwen":
        return "https://dashscope.aliyuncs.com/compatible-mode/v1"
    elif args.llm_model == "gemini":
        return None
    elif args.llm_model == "gpt":
        return "https://aihubmix.com/v1"
    else:
        raise ValueError(f"Unsupported LLM model: {args.llm_model}")