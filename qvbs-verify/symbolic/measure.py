"""Linux wall time and peak child RSS for one verifier invocation."""
import resource,sys,subprocess,time
start=time.monotonic()
rc=subprocess.call(sys.argv[1:])
print(f'{time.monotonic()-start:.3f} s, {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss} KiB',flush=True)
sys.exit(rc)
