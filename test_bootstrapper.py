import sys
sys.path.insert(0, '/home/andre/dev/source/KiCad_SimSuite')

# Test the bootstrapper functionality
try:
    import simsuite.app.deps
    print("Successfully imported simsuite.app.deps")
    
    # Test the ensure_deps function
    success, msg = simsuite.app.deps.ensure_deps()
    print(f"ensure_deps() returned: {success}, {msg}")
    
    if success:
        print("Dependencies are already installed")
    else:
        print("Dependencies need to be installed")
        
    # Test the bootstrap function
    success, msg = simsuite.app.deps.bootstrap_dependencies()
    print(f"bootstrap_dependencies() returned: {success}, {msg}")
    
    print("Bootstrapper test completed successfully!")
    
except Exception as e:
    print(f"Failed to test bootstrapper: {e}")
    import traceback
    traceback.print_exc()