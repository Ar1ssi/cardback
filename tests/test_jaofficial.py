"""Japanese sets TCGdex does not list yet (jaofficial.py: Aura Seeker, M7): the official database's card pages and the
set guide's pop-ups read into TCGdex's Japanese shape, the two merged (a secret rare only the guide shows takes its
regular print's text), and what japanese.py does with them (names, symbols kept in Claude's English, registration of
the official images). Run: python -m unittest discover tests. The checks on the real set need the network."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from svrestyle import cache, jaofficial, japanese

LIVE = bool(os.environ.get("SVRESTYLE_LIVE_M7"))

# The official database's page of Mega Lucario Z ex (M7 057/078), its parts as they are printed
LUCARIO = """<h1 class="Heading1 mt20">メガルカリオZex</h1>
<div class="LeftBox">
  <img class="fit" src="/assets/images/card_images/large/M7/050912_P_MRUKARIOZETTOIEKKUSU.jpg"  alt="メガルカリオZex" />
  <div class="subtext Text-fjalla">
    <img src="/assets/images/card/regulation_logo_1/M7.gif" class="img-regulation" alt="M7" />
&nbsp;057&nbsp;/&nbsp;078&nbsp;
<img src="/assets/images/card/rarity/ic_rare_rr.gif" width="24" />
  </div>
  <span>&nbsp;</span>  <div class="author">
    <h4>イラストレーター</h4>
<a href="/card-search/index.php?regulation_illust=all&illust=takuyoa">takuyoa</a>  </div>
</div>
<div class="RightBox"><div class="RightBox-inner">
  <div class="TopInfo Text-fjalla"><div class="tr">
    <div class="td-l"><span class="type">1&nbsp;進化</span></div>
    <div class="td-r"><span class="hp">HP</span><span class="hp-num">330</span><span class="hp-type">タイプ</span>
      <span class="icon-steel icon"></span></div>
  </div></div>
<h2 class="mt20">特性</h2>
<h4>ハドウシーカー</h4>
<p>このポケモンがバトル場にいるなら、自分の番に1回使える。</p>
<h2 class="mt20">ワザ</h2>
<h4><span class="icon-steel icon"></span><span class="icon-steel icon"></span>ダンシングフィスト<span class="f_right Text-fjalla">120＋</span></h4>
<p>相手のバトルポケモンが「ポケモンex」なら、120ダメージ追加。</p><h2 class="mt20">特別なルール</h2>
<p><p>メガシンカexがきぜつしたとき、相手はサイドを3枚とる。</p></p>
  <table cellpadding="0" cellspacing="0">
    <tr><th>弱点</th><th>抵抗力</th><th>にげる</th></tr>
    <tr>
      <td><span class="icon-fire icon"></span>×2</td>
      <td><span class="icon-grass icon"></span>－30</td>
      <td class="escape"><span class="icon-none icon"></span><span class="icon-none icon"></span></td>
    </tr>
  </table>
</div></div>"""

# Blastoise (016/078 R): its Pokedex line and entry, an Ability with a type symbol in its text, no resistance
BLASTOISE = """<h1 class="Heading1 mt20">カメックス</h1>
<div class="LeftBox">
  <img class="fit" src="/assets/images/card_images/large/M7/050871_P_KAMEKKUSU.jpg"  alt="カメックス" />
  <div class="subtext Text-fjalla">&nbsp;016&nbsp;/&nbsp;078&nbsp;
<img src="/assets/images/card/rarity/ic_rare_r_c.gif" width="24" /></div>
  <div class="card Text-fjalla">
    <h4>No.009　こうらポケモン</h4>
    <p>高さ：1.6 m　　重さ：85.5 kg</p>
    <hr />
    <p>体が 重たく のしかかって 相手を 気絶させる。</p>
  </div>
  <div class="author"><h4>イラストレーター</h4><a href="x">Tonji Matsuno</a></div>
</div>
<div class="RightBox"><div class="RightBox-inner">
  <div class="TopInfo Text-fjalla"><div class="tr">
    <div class="td-l"><span class="type">2&nbsp;進化</span></div>
    <div class="td-r"><span class="hp-num">170</span><span class="hp-type">タイプ</span><span class="icon-water icon"></span></div>
  </div></div>
<h2 class="mt20">特性</h2>
<h4>ぞうすいポンプ</h4>
<p>自分の<span class="icon-water icon"></span>ポケモンが使うワザの、ダメージは「+30」される。</p>
<h2 class="mt20">ワザ</h2>
<h4><span class="icon-water icon"></span><span class="icon-water icon"></span><span class="icon-water icon"></span>ヘビースプラッシュ<span class="f_right Text-fjalla">140</span></h4>
<p></p>
  <table cellpadding="0" cellspacing="0">
    <tr><th>弱点</th><th>抵抗力</th><th>にげる</th></tr>
    <tr><td><span class="icon-electric icon"></span>×2</td><td>--</td>
      <td class="escape"><span class="icon-none icon"></span><span class="icon-none icon"></span><span class="icon-none icon"></span></td></tr>
  </table>
</div></div>"""

REPORTER = """<h1 class="Heading1 mt20">レポーター</h1>
<div class="LeftBox"><img class="fit" src="/assets/images/card_images/large/M7/050932_T_REPOTA.jpg" alt="レポーター" />
  <div class="subtext Text-fjalla">&nbsp;077&nbsp;/&nbsp;078&nbsp;<img src="/assets/images/card/rarity/ic_rare_u_c.gif" /></div>
  <div class="author"><h4>イラストレーター</h4><a href="x">Teeziro</a></div></div>
<div class="RightBox"><div class="RightBox-inner">
  <div class="TopInfo Text-fjalla"><div class="tr"><div class="td-l"></div><div class="td-r"></div></div></div>
<h2 class="mt20">サポート</h2>
<p>自分の山札を2枚引く。相手の手札を見る。</p>
<p>サポートは、自分の番に1枚しか使えない。</p>
</div></div>"""

# The set guide's pop-ups (Keef's Cards): one regular card, the SAR the database does not list yet
GUIDE = """<div id="m7-057" popover class="kp">
<button class="kx" popovertarget="m7-057">×</button><img src="https://cdn.shopify.com/s/files/1/x/files/aura-seeker-m7-057-mega-lucario-z-ex.webp?v=1" alt="Mega Lucario Z ex 057/078"><div>
<h3>Mega Lucario Z ex<span>330<i class="e M"></i></span></h3>
<p class="ks"><span>Pokémon · Metal</span><span>Stage 1 · from Riolu</span></p>
<p class="kj">メガルカリオZex</p>
<section><h4>ABILITY Aura Seeker<small>ハドウシーカー</small></h4>
<p>Once during your turn, you may search your deck for a Supporter.</p>
<h4><i class="e M"></i><i class="e M"></i>Dancing Fist<small>ダンシングフィスト</small><b>120+</b></h4>
<p>If your opponent's Active Pokémon is a Pokémon ex, this attack does 120 more damage.</p>
<p class="kr"><b>Mega Evolution ex rule:</b> 3 Prize cards.</p></section><section><dl>
<div><dt>Rarity</dt><dd>Double Rare (RR)</dd></div>
<div><dt>Illustrator</dt><dd>takuyoa</dd></div>
<div><dt>Pokédex</dt><dd>#0448</dd></div>
<div><dt>Regulation mark</dt><dd>J</dd></div>
</dl></section></div></div>
<div id="m7-113" popover class="kp">
<button class="kx" popovertarget="m7-113">×</button><img src="https://cdn.shopify.com/s/files/1/x/files/aura-seeker-m7-113-crasher-wake-sar.webp" alt="Crasher Wake 113/078"><div>
<h3>Crasher Wake</h3>
<p class="ks"><span>Trainer · Supporter</span></p>
<p class="kj">マキシの熱血</p>
<section><dl>
<div><dt>Rarity</dt><dd>Special Art Rare (SAR)</dd></div>
<div><dt>Illustrator</dt><dd>Tetsuo Hara</dd></div>
<div><dt>Regulation mark</dt><dd>J</dd></div>
</dl></section></div></div>"""


class Detail(unittest.TestCase):
    def test_a_mega_ex(self):
        rec = jaofficial.parse_detail(LUCARIO)
        self.assertEqual(rec["name"], "メガルカリオZex")
        self.assertEqual((rec["localId"], rec["_official"], rec["_rarity"]), ("057", "078", "RR"))
        self.assertEqual((rec["category"], rec["hp"], rec["types"], rec["stage"]), ("Pokemon", 330, ["Metal"], "Stage1"))
        self.assertEqual(rec["suffix"], "EX")
        self.assertEqual(rec["illustrator"], "takuyoa")
        self.assertEqual(rec["abilities"][0]["name"], "ハドウシーカー")
        self.assertEqual(rec["attacks"], [{"cost": ["Metal", "Metal"], "name": "ダンシングフィスト",
                                           "effect": "相手のバトルポケモンが「ポケモンex」なら、120ダメージ追加。",
                                           "damage": "120+"}])
        self.assertEqual(rec["weaknesses"], [{"type": "Fire", "value": "x2"}])
        self.assertEqual(rec["resistances"], [{"type": "Grass", "value": "-30"}])
        self.assertEqual(rec["retreat"], 2)
        self.assertTrue(rec["_rule"].startswith("メガシンカex"))
        self.assertTrue(rec["_image"].endswith("050912_P_MRUKARIOZETTOIEKKUSU.jpg"))

    def test_pokedex_entry_and_symbols(self):
        rec = jaofficial.parse_detail(BLASTOISE)
        self.assertEqual((rec["dexId"], rec["_genus"], rec["_rarity"]), ([9], "こうらポケモン", "R"))
        self.assertEqual(rec["description"], "体が 重たく のしかかって 相手を 気絶させる。")
        self.assertIn("自分の[W]ポケモン", rec["abilities"][0]["effect"])
        self.assertEqual(rec["attacks"], [{"cost": ["Water"] * 3, "name": "ヘビースプラッシュ", "damage": 140}])
        self.assertEqual((rec["resistances"], rec["retreat"], rec["stage"]), ([], 3, "Stage2"))

    def test_a_trainer_without_its_kinds_rule(self):
        rec = jaofficial.parse_detail(REPORTER)
        self.assertEqual((rec["category"], rec["trainerType"]), ("Trainer", "Supporter"))
        self.assertEqual(rec["effect"], "自分の山札を2枚引く。相手の手札を見る。")


class Guide(unittest.TestCase):
    def setUp(self):
        self.patch = mock.patch.object(jaofficial, "_fresh", return_value=GUIDE)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_popups(self):
        g = jaofficial.guide("M7")
        self.assertEqual(set(g), {"057", "113"})
        lucario = g["057"]
        self.assertTrue(lucario["image"].endswith("aura-seeker-m7-057-mega-lucario-z-ex.webp"))
        self.assertEqual((lucario["ja"], lucario["rarity"], lucario["dex"], lucario["mark"], lucario["evolves"]),
                         ("メガルカリオZex", "RR", 448, "J", "Riolu"))
        self.assertEqual([m["name"] for m in lucario["moves"]], ["Aura Seeker", "Dancing Fist"])
        self.assertEqual(g["113"]["rarity"], "SAR")

    def test_merged_records(self):
        wake = {"name": "マキシの熱血", "localId": "076", "_official": "078", "_rarity": "U", "illustrator": "Ryota",
                "category": "Trainer", "trainerType": "Supporter", "effect": "...", "_image": "https://x/076.jpg"}
        lucario = dict(jaofficial.parse_detail(LUCARIO))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cache, "CACHE", Path(d)), \
                mock.patch.object(jaofficial, "_official_records", return_value={"057": lucario, "076": wake}), \
                mock.patch.object(jaofficial, "_evolves_from", return_value="リオル"):
            recs = jaofficial.records("M7")
        self.assertEqual(list(recs), ["057", "076", "113"])
        self.assertEqual(recs["057"]["id"], "M7-057")
        self.assertEqual(recs["057"]["dexId"], [448])                # ex cards print no Pokedex line: the guide's
        self.assertEqual(recs["057"]["evolveFrom"], "リオル")
        self.assertEqual(recs["057"]["rarity"], "Double rare")
        self.assertEqual(recs["057"]["_scans"][0][-5:], ".webp")       # the guide's image first
        sar = recs["113"]
        self.assertEqual((sar["name"], sar["trainerType"], sar["illustrator"], sar["rarity"], sar["_from"]),
                         ("マキシの熱血", "Supporter", "Tetsuo Hara", "Special illustration rare", "076"))
        self.assertEqual(sar["set"]["cardCount"], {"official": 78, "total": 3})


class English(unittest.TestCase):
    def test_symbols_stay_symbols(self):
        fix = japanese._symbol_fix
        self.assertEqual(fix("自分の[W]ポケモンが使うワザ", "attacks used by your Water Pokémon do 30 more damage"),
                         "attacks used by your {W} Pokémon do 30 more damage")
        self.assertEqual(fix("基本[R]エネルギーを1枚", "a Basic Fire Energy card"), "a Basic {R} Energy card")
        self.assertEqual(fix("[W]", "your {W} Pokémon"), "your {W} Pokémon")
        self.assertEqual(fix("ポケモン", "Water Pokémon"), "Water Pokémon")      # no symbol in the Japanese

    def test_a_trainer_of_the_same_name_says_the_same(self):
        asked = []

        def ask(system, user, max_tokens=0):
            asked.append(user)
            return "no"
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cache, "CACHE", Path(d)):
            self.assertTrue(japanese.says_the_same("Draw 2 cards.", "Draw 2 cards.", ask=ask))   # plainly: no asking
            self.assertFalse(asked)
            wake = ("Choose 1 of your {W} Pokémon in play, and put that Pokémon and all cards attached to it into "
                    "your deck. Then, shuffle your deck.")
            old = ("Discard 2 Water Energy cards from your hand. If you do, search your deck for up to 2 cards and put "
                   "them into your hand. Then, shuffle your deck.")
            self.assertFalse(japanese.says_the_same(wake, old, ask=ask))
            self.assertEqual(len(asked), 1)
            self.assertFalse(japanese.says_the_same(wake, old, ask=lambda *a, **k: "yes"))     # cached
            self.assertTrue(japanese.says_the_same("", old))

    def test_names_that_start_like_a_mega(self):
        species = {469: {"en": "Yanmega", "ja": ["メガヤンマ"]}, 154: {"en": "Meganium", "ja": ["メガニウム"]},
                   448: {"en": "Lucario", "ja": ["ルカリオ"]}, 892: {"en": "Urshifu", "ja": ["ウーラオス"]}}
        with mock.patch.object(japanese, "species_names", side_effect=lambda d: species[d]):
            self.assertEqual(japanese.english_name("メガヤンマ", [469]), "Yanmega")
            self.assertEqual(japanese.english_name("メガニウム", [154]), "Meganium")
            self.assertEqual(japanese.english_name("メガルカリオZex", [448]), "Mega Lucario Z ex")
            self.assertEqual(japanese.english_name("いちげきウーラオス", [892]), "Single Strike Urshifu")
            self.assertEqual(japanese.english_name("れんげきウーラオス", [892]), "Rapid Strike Urshifu")

    def test_the_fan_translation_is_a_hint(self):
        rec = {"category": "Pokemon", "name": "ゼニガメ", "dexId": [7], "attacks": [{"name": "みずとばし"}],
               "_en": {"name": "Squirtle", "moves": [{"name": "Splatter"}]}}
        asked = {}

        def ask(system, user, max_tokens=0):
            asked["user"] = user
            return json.dumps({"name": "Squirtle", "attacks": [{"name": "Water Splash"}]})
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cache, "CACHE", Path(d)), \
                mock.patch.object(japanese, "record", return_value=rec), \
                mock.patch.object(japanese, "ja_flavor", return_value=""), \
                mock.patch.object(japanese, "english_name", return_value="Squirtle"):
            japanese.translation("ja-M7-014", ask=ask)
        self.assertIn("unofficial English", asked["user"])
        self.assertIn("Splatter", asked["user"])


class Registration(unittest.TestCase):
    def test_a_stray_edge_on_an_official_image_takes_its_usual_place(self):
        # an 868x1212 image whose top edge is not where the frame's is (a Trainer's frame, Mega Absol Z ex's art)
        usual = japanese.OFFICIAL_EDGES["regular"]
        found = dict(usual, T=usual["T"] - 5.3)
        img = np.zeros((1212, 868, 4), np.uint8)
        with mock.patch.object(japanese, "border_edges", return_value=found):
            sx, sy, ox, oy = japanese.registration(img, "regular")
        t = japanese.EDGES["regular"]
        self.assertAlmostEqual(usual["T"] * sy + oy, t["T"], places=3)
        self.assertAlmostEqual(usual["L"] * sx + ox, t["L"], places=3)


@unittest.skipUnless(LIVE, "set SVRESTYLE_LIVE_M7=1 to read the real set (network)")
class RealSet(unittest.TestCase):
    def test_the_set(self):
        recs = jaofficial.records("M7")
        self.assertGreaterEqual(len(recs), 78)
        self.assertEqual(recs["057"]["name"], "メガルカリオZex")
        self.assertEqual(japanese.normalise("M7-57"), "ja-M7-057")
        self.assertEqual(japanese.era("ja-M7-057"), "me")


if __name__ == "__main__":
    unittest.main()
