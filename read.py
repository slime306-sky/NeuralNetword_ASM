import struct

with open("result.txt", "rb") as f:
    data = f.read()

if len(data) != 40:
    print("Whoa! Output file is the wrong size.")
else:
    output = struct.unpack("ffffffffff", data)
    print("Raw bytes:", data.hex())
    
    max_val = float('-inf')
    max_idx = -1
    
    for i, val in enumerate(output):
        print(f"Output #{i}: {val:.6f}")
        if val > max_val:
            max_val = val
            max_idx = i
    
    print(f"\nMaximum value is {max_val:.6f} at index {max_idx}")



