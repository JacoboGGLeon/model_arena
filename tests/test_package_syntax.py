"""Lazy apps must parse on every Python version supported by the package."""
from pathlib import Path
import model_arena


def test_every_shipped_python_module_compiles():
    root=Path(model_arena.__file__).parent
    problems=[]
    for path in root.rglob('*.py'):
        try:
            compile(path.read_bytes(),str(path),'exec')
        except SyntaxError as error:
            problems.append(f'{path.relative_to(root)}:{error.lineno}: {error.msg}')
    assert not problems,'\n'.join(problems)
