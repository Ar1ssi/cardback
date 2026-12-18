"""forms: Zygarde's forms told apart by their Pokedex entries (no network)."""
import unittest
from unittest import mock

from svrestyle import forms, stage

TEN = "This is Zygarde's form when about 10% of its cells have been gathered."                   # sm6-71
TEN_SWSH = "Born when around 10% of Zygarde’s cells have been gathered from all over."             # swsh12-134
FIFTY = "It's thought to be monitoring the ecosystem. There are rumors that even greater power lies hidden within it."
COMPLETE_SUN = ("This is Zygarde's form at times when it uses its overwhelming power to suppress those who endanger "
                "the ecosystem.")                                                                    # sm3-100
COMPLETE_SWSH = "Born when all of Zygarde’s cells have been gathered together, it uses force to neutralize..."


class FormOf(unittest.TestCase):
    def test_entries(self):
        for entry, label in ((TEN, "10% Forme"), (TEN_SWSH, "10% Forme"), (FIFTY, "50% Forme"),
                             (COMPLETE_SUN, "Complete Forme"), (COMPLETE_SWSH, "Complete Forme")):
            self.assertEqual(forms.own_form("Zygarde", entry).label, label, entry)

    def test_no_entry_or_other_pokemon(self):
        self.assertIsNone(forms.form_of("Zygarde", ""))
        self.assertIsNone(forms.form_of("Zygarde-EX", None))
        self.assertIsNone(forms.form_of("Pikachu", TEN))

    def test_species(self):
        self.assertEqual(forms.species("Zygarde-GX"), "zygarde")
        self.assertEqual(forms.species("Zygarde ex"), "zygarde")
        self.assertEqual(forms.species("Mega Zygarde ex"), "zygarde")


class PreForm(unittest.TestCase):
    def pre(self, stage_, entry, name="Zygarde", evolves="Zygarde"):
        form = forms.pre_form({"name": name, "evolves_from": evolves, "stage": stage_}, entry)
        return form and form.slug

    def test_by_entry(self):
        self.assertEqual(self.pre(1, FIFTY), "zygarde-10")
        self.assertEqual(self.pre(2, COMPLETE_SUN), "zygarde-50")
        self.assertIsNone(self.pre(1, TEN))                 # the lowest form evolves from nothing below it

    def test_by_stage_without_entry(self):
        self.assertEqual(self.pre(1, None), "zygarde-10")
        self.assertEqual(self.pre(2, ""), "zygarde-50")
        self.assertIsNone(self.pre(0, None))
        self.assertIsNone(self.pre("MEGA", None))

    def test_other_lines_untouched(self):
        self.assertIsNone(self.pre(1, FIFTY, name="Kadabra", evolves="Abra"))
        self.assertIsNone(self.pre(3, None, name="Mega Venusaur", evolves="Venusaur"))

    def test_mega_evolves_from_complete(self):
        # me03-047 Mega Zygarde ex set as the custom Mega stage (stage.MEGA) evolving from Zygarde
        self.assertEqual(self.pre(stage.MEGA, None, name="Mega Zygarde"), "zygarde-complete")
        self.assertEqual(self.pre(stage.MEGA, None, name="Mega Zygarde ex"), "zygarde-complete")
        self.assertEqual(forms.own_form("Mega Zygarde ex", "").slug, "zygarde-mega")


class Portrait(unittest.TestCase):
    def test_zygarde_stage_uses_the_form_below(self):
        card = {"name": "Zygarde", "evolves_from": "Zygarde", "stage": 1, "flavor": FIFTY}
        with mock.patch.object(stage, "home_sprite", return_value="pic") as home, \
                mock.patch.object(stage, "find") as find:
            self.assertEqual(stage.portrait(card), "pic")
        home.assert_called_once_with("Zygarde", "zygarde-10")
        find.assert_not_called()

    def test_other_pokemon_found_by_name(self):
        card = {"name": "Kadabra", "evolves_from": "Abra", "stage": 1, "flavor": ""}
        with mock.patch.object(stage, "find", return_value="abra") as find:
            self.assertEqual(stage.portrait(card), "abra")
        find.assert_called_once_with("Abra")


if __name__ == "__main__":
    unittest.main()
