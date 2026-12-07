"""Occupancy constraint groups written by scripts/post/create_restraints_file.py.

phenix.refine constrains the occupancies of the selections inside one
constrained_group to sum to 1. So each run of consecutive multi-conformer
residues with the same altlocs must be ONE group with one selection per
altloc. One group per altloc leaves the altloc occupancies unconstrained.
"""
import os.path as op
import re
import subprocess
import sys

from qfit.utils.mock_utils import BaseTestRunner

SCRIPT = op.join(op.dirname(__file__), "..", "scripts", "post", "create_restraints_file.py")

ATOMS = [("N", 0.0), ("CA", 1.4), ("C", 2.8), ("O", 3.6), ("CB", 1.4), ("OG", 1.0)]


def residue_lines(chain, resi, altlocs, icode="", start=1):
    """SER residue; one copy of every atom per altloc ("" = single conformer)."""
    lines, serial = [], start
    occ = round(1.0 / len(altlocs), 2)
    for alt in altlocs:
        for k, (name, x) in enumerate(ATOMS):
            lines.append(
                "ATOM  %5d  %-3s%1sSER %1s%4d%1s   %8.3f%8.3f%8.3f%6.2f%6.2f           %1s"
                % (serial, name, alt, chain, resi, icode, x + 3.8 * resi,
                   0.5 * k, 0.3 * (ord(alt) - 64 if alt else 0),
                   occ if alt else 1.0, 20.0, name[0])
            )
            serial += 1
    return lines


def groups(params_text):
    """[[selection, ...], ...] for each constrained_group."""
    out = []
    for block in re.findall(r"constrained_group \{(.*?)\}", params_text, re.S):
        out.append([s.strip() for s in re.findall(r"selection = (.*)", block)])
    return out


class TestCreateRestraintsFile(BaseTestRunner):
    def _run(self, residues):
        lines, serial = [], 1
        for res in residues:
            new = residue_lines(*res, start=serial)
            lines += new
            serial += len(new)
        with open("model.pdb", "w") as f:
            f.write("\n".join(lines + ["END"]) + "\n")
        subprocess.check_call([sys.executable, SCRIPT, "model.pdb"])
        with open("qFit_occupancy.params") as f:
            return groups(f.read())

    def test_one_group_per_segment_with_one_selection_per_altloc(self):
        g = self._run([("A", 1, ["A", "B"]), ("A", 2, ["A", "B"]), ("A", 3, [""]),
                       ("A", 4, ["A", "B", "C"]), ("A", 5, [""])])
        assert len(g) == 2
        assert [len(sels) for sels in g] == [2, 3]
        assert g[0][0].startswith("altid A") and g[0][1].startswith("altid B")
        assert "resid 1" in g[0][0] and "resid 2" in g[0][0]
        assert [s.split()[1] for s in g[1]] == ["A", "B", "C"]
        assert "resid 4" in g[1][0] and "resid 5" not in g[1][0]

    def test_altloc_set_change_splits_segment(self):
        # A/B then A/B/C, adjacent: a residue lacking altloc C must not share a
        # group with C, or its occupancies would sum to less than 1.
        g = self._run([("A", 1, ["A", "B"]), ("A", 2, ["A", "B", "C"])])
        assert [len(sels) for sels in g] == [2, 3]

    def test_segment_at_end_of_chain_and_file_is_written(self):
        g = self._run([("A", 1, [""]), ("A", 2, ["A", "B"])])
        assert len(g) == 1 and "resid 2" in g[0][0]

    def test_chains_are_separate_segments_with_their_own_chain_id(self):
        # single-conformer residues close each segment, so this tests the chain
        # change alone (not the end-of-chain flush)
        g = self._run([("A", 7, ["A", "B"]), ("B", 8, ["A", "B"]), ("B", 9, [""])])
        assert len(g) == 2
        assert all("chain A" in s and "chain B" not in s for s in g[0])
        assert all("chain B" in s and "chain A" not in s for s in g[1])

    def test_insertion_codes_are_kept(self):
        g = self._run([("A", 52, ["A", "B"]), ("A", 52, ["A", "B"], "A"), ("A", 53, [""])])
        assert len(g) == 1
        assert "resid 52)" in g[0][0] and "resid 52A)" in g[0][0]
