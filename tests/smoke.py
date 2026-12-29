import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
import yg, gnubg
L = yg.load()
t = gnubg.position_from_id("4HPwATDgc/ABMA")
b = yg.board_from_tuple(t)
o = (yg.Out5 * 1)()
L.yg_eval(ctypes_b := (yg.Board * 1)(b), 1, o, 0)
print(list(o[0])); print(gnubg.evaluate(t, gnubg.cubeinfo(1, -1, 0, 0, (0, 0), 0), gnubg.evalcontext(0, 0, 1, 0, 0.0))[:5])
print(L.yg_classify(b), gnubg.classify(t))
