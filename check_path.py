import sys
print("Python:", sys.executable)
print("\nSys Path:")
for p in sys.path:
    print(p)

try:
    import streamlit
    print("\nStreamlit found at:", streamlit.__file__)
except ImportError as e:
    print("\nStreamlit not found:", e)
