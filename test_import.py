import sys
sys.path.insert(0, '/home/andre/dev/source/KiCad_SimSuite')

# Test importing deps module
try:
    import app.deps
    print("Successfully imported app.deps")
    
    # Test the ensure_deps function
    success, msg = app.deps.ensure_deps()
    print(f"ensure_deps() returned: {success}, {msg}")
except Exception as e:
    print(f"Failed to import or test deps module: {e}")
    import traceback
    traceback.print_exc()