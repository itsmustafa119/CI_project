"""Q1: architecture table, shape trace and two-model reconstruction comparison."""
from contextlib import redirect_stdout
from io import StringIO
from .architecture import describe
from .comparison import compare
from .paths import Q1

def main():
    buf=StringIO()
    with redirect_stdout(buf):
        describe()
    text=buf.getvalue()
    (Q1/'architecture.txt').write_text(text,encoding='utf8')
    print(text,end='')
    compare()

if __name__=='__main__':
    main()
