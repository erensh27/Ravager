"""UCI protocol regressions. Usage: python tests/uci.py ENGINE [ARGS...]."""
import queue
import re
import subprocess
import sys
import threading
import time

p = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, text=True, bufsize=1)
lines = queue.Queue()
errors = []

def read_output():
    for line in p.stdout:
        lines.put(line.strip())
    lines.put(None)

def read_errors():
    errors.extend(p.stderr.readlines())

reader = threading.Thread(target=read_output, daemon=True)
error_reader = threading.Thread(target=read_errors, daemon=True)
reader.start()
error_reader.start()

def send(line):
    p.stdin.write(line + '\n')
    p.stdin.flush()

def wait(prefix):
    output = []
    deadline = time.monotonic() + 60
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError((prefix, p.poll(), ''.join(errors)))
        try:
            line = lines.get(timeout=remaining)
        except queue.Empty:
            raise AssertionError((prefix, p.poll(), ''.join(errors))) from None
        if line is None:
            error_reader.join(timeout=2)
            raise AssertionError((prefix, p.poll(), ''.join(errors)))
        output.append(line)
        if line.startswith(prefix):
            return output

def bestmove():
    output = wait('bestmove ')
    assert re.match(r'bestmove [a-h][1-8][a-h][1-8][nbrq]?(?: |$)', output[-1]), output
    return output

try:
    send('uci')
    wait('uciok')
    send('setoption name Hash value 16')
    for count in (1, 8, 2, 4, 8, 1):
        send(f'setoption name Threads value {count}')
        send('ucinewgame')
        send('isready')
        wait('readyok')
        for _ in range(4):
            send('position startpos')
            send('go infinite')
            send('stop')
            bestmove()
        send('go ponder depth 5')
        wait('info depth 5 ')
        send('isready')
        assert not any(s.startswith('bestmove ') for s in wait('readyok'))
        send('ponderhit')
        bestmove()
        send('setoption name MultiPV value 2')
        send('go depth 5 searchmoves e2e4 d2d4')
        output = bestmove()
        final = [s.split() for s in output if s.startswith('info depth 5 ')]
        assert len(final) == 2 and {s[s.index('pv') + 1] for s in final} == {'e2e4', 'd2d4'}, output
        send('setoption name MultiPV value 1')
        send('setoption name Use NNUE value false')
        send('go depth 4')
        bestmove()
        send('setoption name Use NNUE value true')
    send('quit')
    assert p.wait(timeout=20) == 0
    error_reader.join(timeout=2)
    assert not errors, ''.join(errors)
    print('UCI SMP: immediate stop, ponder, resize, MultiPV and evaluation switching passed')
finally:
    if p.poll() is None:
        p.kill()
        p.wait()
