import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import checks

GOOD = {"bell-nozzle": {"tests.yml": True, "openfoam.yml": True}, "s-duct-inlet": {"tests.yml": True}}
BAD = {"bell-nozzle": {"tests.yml": True, "openfoam.yml": False}, "s-duct-inlet": {"tests.yml": True}}
PAGE = "Top\n<!-- checks -->\nold\n<!-- /checks -->\nBottom\n"


class Status(unittest.TestCase):
    def test_reads_the_badge_of_a_workflow(self):
        self.assertTrue(checks.passing("<svg><title>tests - passing</title></svg>"))
        self.assertFalse(checks.passing("<svg><title>tests - failing</title></svg>"))

    def test_a_check_that_never_ran_has_not_passed(self):
        self.assertFalse(checks.passing("<svg><title>tests - no status</title></svg>"))

    def test_something_that_is_no_badge_is_an_error(self):
        for text in ("", "<html>Too many requests</html>"):
            with self.assertRaises(ValueError):
                checks.passing(text)


class Words(unittest.TestCase):
    def test_says_so_when_everything_passes(self):
        self.assertEqual(checks.sentence(GOOD), "2 projects, 3 automatic checks, all passing.")

    def test_names_the_project_that_fails(self):
        self.assertEqual(checks.sentence(BAD), "2 projects, 2 of 3 automatic checks passing. Not passing: bell-nozzle.")


class Picture(unittest.TestCase):
    def test_has_one_mark_for_each_project(self):
        for dark in (False, True):
            tree = ET.fromstring(checks.draw(GOOD, dark))
            self.assertEqual(len([e for e in tree.iter() if e.get("class", "").startswith("m")]), 2)

    def test_a_failure_looks_different(self):
        self.assertEqual(checks.draw(GOOD, False).count("m good"), 2)
        self.assertEqual(checks.draw(BAD, False).count("m good"), 1)
        self.assertEqual(checks.draw(BAD, False).count("m bad"), 1)

    def test_stands_still_for_people_who_want_less_motion(self):
        self.assertIn("prefers-reduced-motion", checks.draw(GOOD, False))


class Projects(unittest.TestCase):
    def test_counts_only_repositories_that_are_projects(self):
        found = checks.projects([{"name": n, "fork": f, "archived": False} for n, f in (("bell-nozzle", False), ("sewonzion86", False), ("sewonzion86.github.io", False), ("somebody-elses", True))])
        self.assertEqual(found, ["bell-nozzle"])


class Page(unittest.TestCase):
    def run_main(self, collect):
        folder = Path(tempfile.mkdtemp())
        (folder / "images").mkdir()
        (folder / "README.md").write_text(PAGE, encoding="utf-8")
        with mock.patch.object(checks, "ROOT", folder), mock.patch.object(checks, "collect", collect):
            try:
                checks.main()
            except OSError:
                pass
        return folder

    def test_changes_only_the_marked_part(self):
        text = (self.run_main(lambda: GOOD) / "README.md").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("Top\n<!-- checks -->\n") and text.endswith("\n<!-- /checks -->\nBottom\n"))
        self.assertIn("all passing.", text)
        self.assertNotIn("old", text)

    def test_changes_nothing_when_github_does_not_answer(self):
        folder = self.run_main(mock.Mock(side_effect=OSError("no answer")))
        self.assertEqual((folder / "README.md").read_text(encoding="utf-8"), PAGE)
        self.assertEqual(list((folder / "images").iterdir()), [])

    def test_changes_nothing_when_no_project_is_found(self):
        folder = self.run_main(lambda: {})
        self.assertEqual((folder / "README.md").read_text(encoding="utf-8"), PAGE)


if __name__ == "__main__":
    unittest.main()
