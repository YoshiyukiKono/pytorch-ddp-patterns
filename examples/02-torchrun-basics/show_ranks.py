import os
import socket

def main():
    print(
        "hostname=", socket.gethostname(),
        "RANK=", os.environ.get("RANK"),
        "LOCAL_RANK=", os.environ.get("LOCAL_RANK"),
        "WORLD_SIZE=", os.environ.get("WORLD_SIZE"),
    )

if __name__ == "__main__":
    main()
