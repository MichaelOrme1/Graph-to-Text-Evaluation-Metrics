import torch
import psutil

def main():
    # Display system RAM
    mem = psutil.virtual_memory()
    print(f"System RAM: {mem.total / 1024**3:.2f} GB\n")
    if torch.cuda.is_available():
        num_devices = torch.cuda.device_count()
        print(f"{num_devices} CUDA device(s) found:")
        for i in range(num_devices):
            props = torch.cuda.get_device_properties(i)
            print(f"- Device {i}:")
            print(f"Name: {torch.cuda.get_device_name(i)}")
            print(f"Compute Capability: {torch.cuda.get_device_capability(i)}")
            print(f"Total Memory: {props.total_memory / 1024**3:.2f} GB")
            print(f"Multi-Processor Count: {props.multi_processor_count}")
            print(f"Warp Size: {props.warp_size}\n")

if __name__ == "__main__":
    main()
