from .icl import ICLMethod
# from .sft import SFTMethod
from .direct import DirectMethod
from .factor import FactorMethod
# from .rl import RLMethod

def get_method(method_name, **kwargs):
    """
    Initialize and return a method instance based on the given method_name.

    Args:
        method_name (str): The name of the method to initialize.
        **kwargs: Additional keyword arguments for method initialization.

    Returns:
        An instance of the requested method.

    Raises:
        ValueError: If the method_name is not recognized.
    """
    if method_name.lower() == "icl":
        return ICLMethod(**kwargs)
    elif method_name.lower() == "sft":
        return SFTMethod(**kwargs)
    elif method_name.lower() == "factor":
        return FactorMethod(**kwargs)
    elif method_name.lower() == "direct":
        return DirectMethod(**kwargs)
    elif method_name.lower() == "rl":
        return RLMethod(**kwargs)
    else:
        raise ValueError(f"Unknown method name: {method_name}")
