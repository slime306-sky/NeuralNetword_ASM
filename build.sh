nasm -f elf main.asm -o main.o
gcc -m32 -no-pie main.c main.o -o mnistNN 
./mnistNN "$1"
timeout 3s python3 show.py "$1"