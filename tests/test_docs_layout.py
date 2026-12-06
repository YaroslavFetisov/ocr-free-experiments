"""
Each document has one job, and says what it is.

Eight markdown files had grown at the project root with overlapping and partly
contradictory contents. METHOD_DEFINITION_AUDIT.md carried 250 lines of audit
declaring two "critical contradictions" that had already been fixed -- one
definition of L_geo where it claimed three, `visual.merger` in the architecture
diagram where it claimed a cross-attention block. PROGRESS.md restated run-2
result tables that ROADMAP.md already held, alongside a runbook for a run that
had finished and a checkpoint-selection defect that had since been repaired. The
agent rules lived in two files at once.

A reader could not tell which document to believe, and neither could an agent.
These tests fix the set, require every document to declare its own job in its
own words, and require the index in README.md to list exactly that set -- so a
new file cannot appear without a stated purpose and a place in the index.
"""
import os
import re
import unittest

# The working documents live in notes/, which is git-ignored.
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notes")
if not os.path.isdir(ROOT):  # a public clone has no working documents; nothing to check
    raise unittest.SkipTest("notes/ is local-only (.gitignore)")

# The document set. One line each, and the line is the whole justification for
# the file existing separately from the others.
EXPECTED = {
    "README.md": "наукова специфікація методу",
    "HYPOTHESES.md": "гіпотези та критерії їх перевірки",
    "METHOD_CRITERIA.md": "академічні критерії «методу навчання»",
    "TRAINING_CONTRACT.md": "контракти блоків навчання",
    "ROADMAP.md": "етапи, статус і результати прогонів",
    "DECISIONS.md": "рішення та обмеження, не очевидні з коду",
    "AGENTS.md": "правила для агентів",
}

PURPOSE = re.compile(r"^>\s*\*\*Призначення:\*\*\s*(.+?)\s*$", re.MULTILINE)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _root_docs():
    return sorted(n for n in os.listdir(ROOT) if n.endswith(".md"))


class TestTheDocumentSetIsFixed(unittest.TestCase):

    def test_exactly_these_documents_exist(self):
        found = set(_root_docs())
        extra = sorted(found - set(EXPECTED))
        missing = sorted(set(EXPECTED) - found)
        self.assertEqual(
            (extra, missing), ([], []),
            "unexpected: %s; missing: %s -- a new document needs a job no other "
            "document already has" % (extra, missing))

    def test_no_stray_rule_file_outside_the_set(self):
        """The agent rules were duplicated in .agents/rules/ as well."""
        stray = []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames
                           if d not in {".git", "results", "data", "notebooks",
                                        "__pycache__", ".pytest_cache"}]
            if os.path.abspath(dirpath) == os.path.abspath(ROOT):
                continue
            for name in filenames:
                if name.endswith(".md"):
                    stray.append(os.path.relpath(os.path.join(dirpath, name), ROOT))
        self.assertEqual(
            stray, [],
            "documentation belongs at the project root where the index can see "
            "it:\n  " + "\n  ".join(stray))


class TestEveryDocumentDeclaresItsJob(unittest.TestCase):

    def test_each_states_a_purpose(self):
        missing = []
        for name in EXPECTED:
            path = os.path.join(ROOT, name)
            if not os.path.isfile(path):
                continue
            if not PURPOSE.search(_read(path)):
                missing.append(name)
        self.assertEqual(
            missing, [],
            'each document needs a line "> **Призначення:** ..." near the top:\n  '
            + "\n  ".join(missing))

    def test_no_two_documents_claim_the_same_job(self):
        seen = {}
        clashes = []
        for name in EXPECTED:
            path = os.path.join(ROOT, name)
            if not os.path.isfile(path):
                continue
            match = PURPOSE.search(_read(path))
            if not match:
                continue
            purpose = match.group(1).strip().lower()
            if purpose in seen:
                clashes.append("%s and %s both claim %r" % (seen[purpose], name, purpose))
            seen[purpose] = name
        self.assertEqual(clashes, [], "\n  ".join(clashes))


class TestTheIndexMatchesTheDirectory(unittest.TestCase):
    """README.md carries the map; a document nobody links to is a document nobody reads."""

    def test_readme_links_every_document(self):
        readme = _read(os.path.join(ROOT, "README.md"))
        linked = set(re.findall(r"\(([A-Z_]+\.md)\)", readme))
        expected = set(EXPECTED) - {"README.md"}
        missing = sorted(expected - linked)
        self.assertEqual(
            missing, [],
            "README.md does not link: " + ", ".join(missing))


if __name__ == "__main__":
    unittest.main()
