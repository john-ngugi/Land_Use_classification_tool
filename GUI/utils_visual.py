def log(message, logger=None):
    """
    Universal logging function.
    
    Args:
        message (str): Message to log
        logger (callable): Optional function (e.g. Tkinter log_message)
    """
    if logger:
        logger(message)
    else:
        print(message)
