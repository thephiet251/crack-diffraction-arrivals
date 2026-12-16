"""The generic test crack C_E, produced by make_crack_spiral.py.

A two-turn spiral in Omega = (0,6)^2 satisfying the standing assumptions of
the paper: no three vertices collinear (minimum sine 0.0509 over the 56
triples), no inner sector angle within 8% of a non-diffractive value 2pi/N,
no two arrivals equal anywhere on the boundary, and a point of C-hat of
visibility depth 3.
"""
VERTS = [(0.4408, 0.2542), (5.4245, 0.9380), (5.5409, 5.5498),
         (0.8290, 5.0437), (0.4138, 1.2576), (3.9068, 1.5297),
         (4.4547, 4.0183), (1.2051, 4.1745)]
SEGS = [(i, i+1) for i in range(7)]
CRACK_E = dict(verts=VERTS, segs=SEGS)
NAMES_E = list("ABCDEFGH")
