# Replacing a GPU kernel in a running engine. From the repository root, with the engine on 127.0.0.1:8090
# started with --kernel-dir kernels:    vhs tools/demos/kernels.tape
Output docs/kernels.gif
Set Shell bash
Set FontSize 15
Set Width 1100
Set Height 700
Set Padding 18
Set TypingSpeed 28ms
Set Theme "GitHub Dark"

Hide
Type "export PS1='$ ' PYTHONPATH=python/src PYTHON_BASIC_REPL=1 PATH=$PWD/python/.venv/bin:$PATH && clear" Enter
Show

Type "tail -11 kernels/matmul_nt.plain.cu     # a matrix product, written the slow way" Enter
Sleep 3s
Type "python -q" Enter
Sleep 500ms
Type "import tensorlens; lens = tensorlens.connect()" Enter
Sleep 900ms
Type `speed = lambda: round(lens.generate("Once upon a time", 16).tokens_per_second)` Enter
Type "speed()                                  # tokens/s with the engine's own kernel" Enter
Sleep 2.5s
Type `lens.set_kernel("matmul_nt", "plain")    # compiled and swapped in, no restart` Enter
Sleep 2.5s
Type "speed()" Enter
Sleep 9s
Type `lens.set_kernel("matmul_nt", "builtin")` Enter
Sleep 1.5s
Type "speed()" Enter
Sleep 3.5s
