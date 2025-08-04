import time
import subprocess

i = 0
while True:
    subprocess.run(['bash', 'build.sh', str(i)])
    i += 1
    time.sleep(0.2)

