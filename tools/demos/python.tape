# The Python client against a running engine. From the repository root, with the engine on 127.0.0.1:8090
# and numpy importable:    vhs tools/demos/python.tape
Output docs/python.gif
Set Shell bash
Set FontSize 16
Set Width 1100
Set Height 640
Set Padding 18
Set TypingSpeed 28ms
Set Theme "GitHub Dark"

Hide
Type "export PS1='$ ' PYTHONPATH=python/src PYTHON_BASIC_REPL=1 PATH=$PWD/python/.venv/bin:$PATH && clear" Enter
Show

Type "python -q" Enter
Sleep 600ms
Type "import tensorlens" Enter
Sleep 800ms
Type "lens = tensorlens.connect()" Enter
Sleep 500ms
Type `run = lens.generate("The capital of France is", max_tokens=8)` Enter
Sleep 1.2s
Type "run" Enter
Sleep 2.2s
Type "run.tokens[:5], run.resid_norm.shape" Enter
Sleep 2.2s
Type "run.lens(position=4, visit=47)[:2]      # the logit lens before the last layer" Enter
Sleep 2.6s
Type "lens.activation(visit=20, position=4)   # any activation, as numpy" Enter
Sleep 2.6s
Type `with lens.steer(layer=20, towards=" London", scale=16):` Enter
Type `    lens.generate("The capital of France is", 8).text` Enter
Enter
Sleep 3s
Type `lens.generate("The capital of France is", 8).text   # and back` Enter
Sleep 3.5s
