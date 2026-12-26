import json
import re
import unittest
import xml.etree.ElementTree as ET

import wing


def form(section, angle):
    return f"### Wing number\n\n{section}\n\n### Angle to the wind\n\n{angle}\n"


class Reading(unittest.TestCase):
    def test_reads_the_form(self):
        self.assertEqual(wing.read(form("2412", "4")), ("2412", 4.0))

    def test_understands_the_ways_people_write_a_wing(self):
        for text in ("NACA 2412", "naca2412", " 2412 ", "NACA-2412", "Naca  2412."):
            self.assertEqual(wing.read(form(text, "4"))[0], "2412", text)

    def test_understands_the_ways_people_write_an_angle(self):
        for text, angle in (("4°", 4), ("4 degrees", 4), ("4,5", 4.5), ("+6 deg", 6), ("-3", -3), ("−3", -3), ("– 3", -3), ("_No response_", 4), ("", 4)):
            self.assertEqual(wing.read(form("0012", text))[1], angle, text)

    def test_reads_windows_line_ends(self):
        self.assertEqual(wing.read(form("2412", "4").replace("\n", "\r\n")), ("2412", 4.0))

    def test_refuses_wings_it_cannot_do(self):
        for text in ("23012", "abc", "0000", "2401", "24", "", "2412 and 0012", "_No response_"):
            with self.assertRaises(wing.Refused, msg=text):
                wing.read(form(text, "4"))

    def test_refuses_angles_far_from_normal_flight(self):
        for text in ("40", "-9", "14.5", "nan", "inf", "1e1", "four"):
            with self.assertRaises(wing.Refused, msg=text):
                wing.read(form("2412", text))

    def test_never_repeats_what_was_typed(self):
        for body in (form("<img src=x onerror=1>", "4"), form("2412", "@everyone"), "something else"):
            with self.assertRaises(wing.Refused) as caught:
                wing.read(body)
            self.assertNotRegex(str(caught.exception), "img|everyone|something else")


class Calculating(unittest.TestCase):
    def test_names_the_side_where_the_flow_lets_go_first(self):
        up, down = wing.calculate("0012", 6), wing.calculate("0012", -6)
        self.assertEqual((up["side"], down["side"]), ("upper", "lower"))
        self.assertAlmostEqual(up["separation"], down["separation"], places=6)
        self.assertIn("lets go first on the upper side", wing.answer(up, "P"))
        self.assertIn("lets go first on the lower side", wing.answer(down, "P"))

    def test_gives_the_numbers_of_the_solver(self):
        r = wing.calculate("2412", 4)
        self.assertAlmostEqual(r["lift"], 0.740, 3)
        self.assertAlmostEqual(r["check"], 0.7425, 3)
        self.assertAlmostEqual(r["fastest"], 1.56, 2)
        self.assertAlmostEqual(r["mach"], 0.543, 3)
        self.assertAlmostEqual(r["separation"], 0.336, 3)

    def test_a_symmetric_wing_without_angle_has_no_lift(self):
        self.assertLess(abs(wing.calculate("0012", 0)["lift"]), 1e-3)

    def test_a_negative_angle_pulls_down(self):
        self.assertLess(wing.calculate("0012", -4)["lift"], -0.4)

    def test_calculates_the_whole_range_it_accepts(self):
        for code in ("0004", "9999", "1098", "8224", "4999", "9104"):
            for angle in (-8, 14):
                r = wing.calculate(code, angle)
                for name in ("lift", "check", "fastest", "mach"):
                    self.assertTrue(abs(r[name]) < 12, f"{code} {angle} {name} {r[name]}")


class Drawing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = wing.calculate("2412", 4)
        cls.flow = wing.streamlines(cls.result)
        cls.pictures = [wing.draw(cls.result, cls.flow, dark, card) for dark in (False, True) for card in (False, True)]

    def test_is_a_picture_without_scripts_or_links(self):
        for text in self.pictures:
            names = {e.tag.split("}")[1] for e in ET.fromstring(text).iter()}
            self.assertLessEqual(names, {"svg", "title", "style", "defs", "clipPath", "rect", "image", "path", "g", "circle", "text"})
            self.assertNotIn("http", text.replace("http://www.w3.org/2000/svg", ""))

    def test_light_and_dark_differ(self):
        self.assertNotEqual(self.pictures[1], self.pictures[3])

    def test_stands_still_for_people_who_want_less_motion(self):
        for text in self.pictures:
            self.assertRegex(text, r"@media \(prefers-reduced-motion: ?reduce\)\{[^}]*animation-play-state: ?paused")

    def test_stays_small(self):
        for text in self.pictures:
            self.assertLess(len(text), 90_000)

    def test_no_pull_shines_through_the_lower_side_of_a_lifting_wing(self):
        r = wing.calculate("0012", 12)
        x, y, colour = wing.pressure(r)
        body = wing.inside((x[None, :] + 1j * y[:, None]).ravel(), r["shape"]).reshape(colour.shape)
        edge = body[:-1] & ~body[1:]
        self.assertGreater(edge.sum(), 10)
        self.assertGreater(colour[:-1][edge].min(), -0.05)

    def test_air_flows_around_the_wing_and_not_through_it(self):
        for code, angle in (("2412", 4), ("0012", 14), ("1098", 0), ("8224", -8)):
            r = wing.calculate(code, angle)
            lines = wing.streamlines(r)
            self.assertGreaterEqual(len(lines), 9, code)
            for times, points in lines:
                self.assertFalse(wing.inside(points, r["shape"]).any(), f"{code} {angle}")
                self.assertGreater(points[-1].real, r["view"][0] / 2)
                self.assertTrue((times[1:] > times[:-1]).all())


class Answering(unittest.TestCase):
    def test_names_the_wing_and_shows_both_ways_to_the_lift(self):
        text = wing.answer(wing.calculate("2412", 4), "https://example.org/x")
        for part in ("NACA 2412 at 4°", "0.740", "0.742", "1.56", "34%", "0.54"):
            self.assertIn(part, text)

    def test_warns_near_the_stall(self):
        self.assertIn("stall", wing.answer(wing.calculate("2412", 12), ""))
        self.assertNotIn("stall", wing.answer(wing.calculate("2412", 4), ""))

    def test_warns_about_very_thick_wings(self):
        self.assertIn("thick", wing.answer(wing.calculate("1098", 4), ""))

    def test_uses_a_real_minus_sign(self):
        self.assertIn("at −3°", wing.answer(wing.calculate("2412", -3), ""))


class Remembering(unittest.TestCase):
    def test_the_newest_comes_first_and_five_stay(self):
        seen = []
        for n in range(7):
            seen = wing.remember(seen, {"code": f"{n}412", "angle": 4, "user": "a", "issue": n})
        self.assertEqual([e["issue"] for e in seen], [6, 5, 4, 3, 2])

    def test_the_same_wing_is_listed_once(self):
        seen = wing.remember([{"code": "2412", "angle": 4, "user": "a", "issue": 1}, {"code": "0012", "angle": 0, "user": "b", "issue": 2}], {"code": "2412", "angle": 4, "user": "c", "issue": 3})
        self.assertEqual([e["issue"] for e in seen], [3, 2])

    def test_changes_only_the_marked_parts_of_the_page(self):
        page = "Top\n<!-- wing -->\nold\n<!-- /wing -->\nMiddle \\1 $&\n<!-- latest -->\nold\n<!-- /latest -->\nBottom\n"
        new = wing.page(page, wing.calculate("0012", 2), [{"code": "0012", "angle": 2, "user": "some-one", "issue": 9}])
        self.assertTrue(new.startswith("Top\n<!-- wing -->\n") and new.endswith("\n<!-- /latest -->\nBottom\n"))
        self.assertIn("\n<!-- /wing -->\nMiddle \\1 $&\n<!-- latest -->\n", new)
        self.assertNotIn("old", new)
        for part in ("NACA 0012 at 2°", "issues/9", "some-one"):
            self.assertIn(part, new)

    def test_stops_when_the_page_has_no_marks(self):
        with self.assertRaises(ValueError):
            wing.page("Top\n", wing.calculate("0012", 2), [])

    def test_an_empty_list_leaves_no_empty_line_behind(self):
        new = wing.page("<!-- wing -->\n<!-- /wing -->\n<!-- latest -->\n<!-- /latest -->", wing.calculate("2412", 4), [])
        self.assertTrue(new.endswith("<!-- latest -->\n<!-- /latest -->"))


if __name__ == "__main__":
    unittest.main()
