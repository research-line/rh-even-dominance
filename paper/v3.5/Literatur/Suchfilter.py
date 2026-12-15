"""Reading lists, not mathematical verdicts. Offline, UTF-8. 15 December 2026."""

from pathlib import Path
import collections, gzip, hashlib, html, io, json, os, re, sys, unicodedata, csv, time, itertools

C = collections.Counter


def Y(x):
    return x["first"][:4] in ("2024", "2025")


def norm(v):
    v = unicodedata.normalize("NFC", v.casefold().replace("ß", "ss"))
    v = re.sub(r"리만\s*가설", " riemann hypothesis ", v).replace("증명", " proof ")
    v = unicodedata.normalize("NFKD", v)
    return re.sub(
        r"\s+", " ", re.sub(r"[^\w]+", " ", "".join(c for c in v if not unicodedata.combining(c)).replace("_", " "))
    ).strip()


def rx(s):
    return re.compile(s, re.I)


target = {
    "RH": rx(
        r"riem+an+n?(?:sche[nrs]?| ?s)?\s*(?:h[yi]poth|ipot|zad|vermut|conj|h[yi]pot|zeta|hupoth|h[yi]potes|proof|disproof|vermout|z function)|(?:hipotes|hypothes|ipotes|conj|congettur|vermut|hipotez|гипотез|予想)\w*\s+(?:(?:de|di|da|della|des|du|of|von|del|de la)\s+)?(?:rieman|риман)|риман[а-я]* .{0,14}гипотез|黎曼(?:假设|假設|猜想|予想)|リーマン予想|리만 ?가설|\b(?:erh|grh|rh)\b|hilbert\s*polya|critical line|reimann proof|(?:rieman+n?|zeta) (?:prime|auxiliary function)|\bqrh proof|riemann.{0,8}goldbach|(?:non\s*trivial|zeta|xi|zetafunction)\s*(?:zero|root)|(?:riemann|zeta|xi) .{0,12}function.{0,58}(?:zero|vanish|root)|robin s? ?(?:in)?equality|nicolas s? (?:criterion|inequal)|lagarias s? ?(?:criterion|inequal)|li s? ?(?:criter|coeff)|nyman beurling|baez duarte"
    ),
    "abc": rx(
        r"\ba\s*b\s*c ?(?:conj|inequal|vermut|cong|hypoth|proble|tri(?:p|a)|theor|bound|schranke|予想|猜想|convict|推測|猜测|猜測)|(?:conjectur|conjetur|congettur|inequal|vermut|гипотез)\w*(?: d[euls]?)?\s+abc\b|[aа][bв][cс] ?(?:予想|猜想)|szpiro|mass(?:er|ers) oesterle|oesterle masser|mochizuki|inter ?universal teich|teichmuller theor|(?:\babc\b.{0,34}(?:radical|rad [abc]|oesterle|masser|diophantine|coprime|elliptic curve|math ver|number theory))|\biut(?:t|heory)?\b"
    ),
}
aim = rx(
    r"\b(?:proofs?|proves?|proved|proving|demonstration|demostra\w*|preuve\w*|beweis\w*|beleg\w*|beweise[nrt]?|prouver?\w*|risoluzion\w*|dimostra\w*|proved?|prueba\w*|prova|verifica\w*|establish(?:ed|es|ing)?|affirmative|solv(?:e|ed|ing|es)|solutions?|resolves?|resolution|confirm\w*|unconditional\w*|settles?|dispro\w*|refut\w*|negation|false|counter\s*example\w*|holds|true|correct|falsch|wid[e]?rleg\w*|опроверж\w*|доказ\w*)\b|(?:证明|証明|反例|解決|证伪|证明了|反証|證明|증명)"
)
constraint = rx(
    r"(?:assuming|assume|if (?:the )?|under (?:the )?|assuming (?:the )?|conditional on (?:the )?|implied by (?:the )?|equivalent to (?:the )?|consequence of (?:the )?|subject to (?:the )?|implications? of (?:the )?|application of (?:the )?)(?:riemann|(?:g|e)?rh\b|generalized riemann|generalised riemann|abc|the abc)|\b(?:conditional proof|on the assumption|assuming (?:the|that)|partial (?:proof|result)|weaker (?:version|form)|heuristic proof|proof sketch|not (?:a |an )?(?:full |complete |unconditional |valid )?proof|does not (?:prove|claim)|no (?:claim|proof))\b"
)
red = rx(
    r"\b(?:counter\s*example\w*|disprov\w*|disproof|false|falsch|falsif\w*|widerleg\w*|refut(?:ation|ing|e[sd]?)|off (?:the )?(?:critical )?line zero|opposite of|non\s*validity|failur\w* of (?:the )?(?:riemann|abc)|negation of (?:the )?(?:riemann|abc)|oprov|опроверж\w*)\b|(?:反例|反証|证伪)"
)
notice = rx(
    r"\b(?:withdraw\w*|retract(?:ed|ion|ing)?|retir(?:e|ada|ado)|zuruckgezog\w*|rucknahme\w*|correcti(?:on|ng)|corrigendum|errat(?:um|a)|fatal (?:error|flaw|gap)|serious (?:error|flaw|gap)|gap in (?:the|my) proof|invalid (?:argument|proof)|flaw(?:s|ed)? in|failed (?:attempt|proof)|proof failed|unproved (?:step|lemma))\b|撤回|撤稿"
)
direct = rx(
    r"\b(?:proof|proving|solution|resolutio\w*|disproof|disproving|refutation|beweis|preuve|demonstration|dimostrazione|prueba|prova|solving|counterexample|counter example|proofs|demostracion)\b"
)
strict = {
    "RH": rx(
        r"riem+an+n?(?:sche[nrs]?| ?s)?\s*(?:h[yi]poth|ipot|zad|vermut|conj|h[yi]pot|hupoth|h[yi]potes|proof|disproof|vermout|z function)|(?:hipotes|hypothes|ipotes|conj|congettur|vermut|hipotez|гипотез|予想)\w*\s+(?:(?:de|di|da|della|des|du|of|von|del|de la)\s+)?(?:rieman|риман)|риман[а-я]* .{0,14}гипотез|黎曼(?:假设|假設|猜想)|リーマン予想|리만 ?가설|\b(?:erh|grh|rh)\b|all .{0,22}(?:zeros|roots).{0,40}(?:critical line|real part)|\b(?:no|all) (?:the )?non ?trivial (?:zeros?|roots?)\b"
    ),
    "abc": rx(
        r"\ba\s*b\s*c ?(?:conj|inequal|vermut|cong|hypoth|tri(?:p|a)|bound|schranke|予想|猜想|推測)|(?:conjectur|conjetur|congettur|inequal|vermut|гипотез)\w*(?: d[euls]?)?\s+abc\b|[aа][bв][cс] ?(?:予想|猜想)|szpiro|mass(?:er|ers) oesterle|oesterle masser"
    ),
}
bad = rx(
    r"rhesus|rh factor|rheumatoid|relative humidity|retinoic|retinal|rh blood|rh antigen|rh antibodies|alkal|rosen hydride|regression hazard|abacav|abc transport|approximate bayesian|atp binding cassette|abc analysis|abc company|artificial bee colony|abc television"
)
routes = {
    "RH": [
        (
            "Sphäre und spektraler Abstieg · IV",
            r"clifford torus|ktynski|echo (?:map|operator)|sccmu|stereograph|descen[dt] .{0,10}spectr",
        ),
        (
            "Horizontale Krümmung · IV",
            r"log convex|horizontal|hardy s? function|speiser|logarithmic deriv|modulus of (?:the )?(?:riemann|zeta)|gram points?|hardy z function|convexity of (?:the )?(?:riemann|zeta)",
        ),
        (
            "Li und Robin · I, IV",
            r"robin|lagarias|superabundant|colossally abundant|highly composite|nicolas|divisor sum|sum of divisors|li s? ?(?:criter|coeff|posit)|keiper|bombieri lagarias|ramanujan sum",
        ),
        (
            "Weil und Gram · II, III",
            r"weil s? ?(?:criterion|positiv|explicit|form)|explicit formula|weil guinand|guinand weil|beurling nyman formal|gram matri|reflection positivity|ost?erwalder|positiv.{0,30}quadratic form|selberg trace",
        ),
        ("Nyman–Beurling · V", r"nyman|beurling|baez duarte|hilbert space criterion|muntz|fractional part"),
        (
            "Nullstellenfluss · III, IV",
            r"brui[jn]|newman constant|heat (?:equation|flow)|deformation|p[oó]lya frequency|laguerre p[oó]lya|jensen polyn|hyperbolicity|lee yang|tur[aá]n inequal",
        ),
        (
            "Operatoren und Determinanten · III, IV",
            r"operator|hilbert polya|quantum|hamilton|self adjoint|spectra[lm]|eigenvalu|eigenfun|trace formula|trace class|hermitian|carleman|determinant|dirac|de branges|hermite biehler|schrodinger|(?:random|unitary) matri",
        ),
        (
            "Thermodynamik · I",
            r"gibbs|thermodynam|entropy|boltzmann|partition function|statistical mechanics|transfer operators?|free energy|spin chain",
        ),
        (
            "Primzahlfehler und Primzahlsummen · IV",
            r"mertens|moebius|mobius|prime count|prime distribution|distribution of prime|chebyshev|euler product|prime number theorem|error term|prime gaps?|von koch|mangoldt|liouville|mollif|dirichlet series|explicit (?:estimate|bound)",
        ),
        (
            "Theta-Kern und Fourier-Analyse · III",
            r"theta|jacobi|fourier|mellin|laplace transform|poisson|cosine|heat kernel|wavelet",
        ),
        (
            "Symmetrie und Fortsetzung · IV",
            r"functional equation|analyt(?:ic|ical) continuation|argument principle|residue theorem|contour|integral representation|conformal|critical strip|cauchy|hadamard|mirror|symmetr|reflection|gamma function|alternating series",
        ),
        (
            "Vergleich und Transfer · IV",
            r"finite fields?|over function fields?|curves over|langlands|frobenius|algebraic geometry|dirichlet character|dedekind|elliptic curve|cohomolog|pell equat|generaliz|generalis|extended riemann|\\bgrh\\b|artin l|modular form|l functions|tensor geometry",
        ),
        (
            "Zahlentest · IV",
            r"numerical|numeric|computer assisted|simulation|interval arithmetic|dataset|computation|visualiz|verifi|algorithmic check",
        ),
        (
            "Formale Prüfung · IV, V",
            r"\blean[ ]?[34]?\b|formalization|formalisation|mathlib|coq|isabelle|verified proof|theorem provers?",
        ),
    ],
    "abc": [
        (
            "IUT und Teichmüller-Räume · A",
            r"\biut|teichmuller|mochizuki|kummer theor|hodge theat|frobenioid|anabeli|interuniversal|joshi|lan[d]?a report",
        ),
        (
            "Frey-Kurve und Szpiro · A",
            r"szpiro|frey|conductor|elliptic curve|discriminant|j invariant|tate curve|elliptic log",
        ),
        (
            "Modulare Symbole und Normen · A, B",
            r"hecke|petersson|modular symbol|modular form|manin|congruence module|newform|adjoint l|shimura|fitting ideal",
        ),
        (
            "Höhen, Roth und Vojta · A",
            r"heights?|hyperbolic|roth s? ?(?:theorem|inequal)|subspace theorem|product formula|diophantine approximation|vo[jiy]ta|nevanlinna|logarithmic (?:forms|differentials)|arakelov",
        ),
        (
            "Ausnahmemengen und Quantoren · A",
            r"exceptio|almost all|density|sparse|rare|positive proportion|statistical|asymptotic (?:count|number)|typical|on average|averaged|average order",
        ),
        (
            "Qualität und Gegenproben · B",
            r"abc hit|abc triple|high quality|(?:search|large) (?:for )?(?:abc|triples)|quality|extremal|counter ?example|mersenne|reyssat|dataset|computational|numerical",
        ),
        (
            "Radikal und Primträger · A, B",
            r"radical|prime (?:divisor|support|factor|power)|squarefree|powerful number|abc inequal|smooth number|primorial|coprimality|coprime",
        ),
        (
            "Kongruenz und Bewertungen · A, B",
            r"congruenc|valuation|modul[ou]|p adic|hensel|lifting the exponent|local obstruction|tropical|theta functions?",
        ),
        (
            "Analoga und Transfer · A",
            r"mason stothers|mason s theorem|function field|polynomial|stothers|over number fields?|finite field|number field|belyi|fermat|beal|catalan|s unit|pillard|diophantine equation|pell equat",
        ),
        (
            "Formale Prüfung · A",
            r"\blean[ ]?[34]?\b|formalization|formalisation|mathlib|coq|isabelle|verified proof|theorem prover",
        ),
    ],
}
routes = {k: [(l, rx(a.replace("\\\\b", "\\b"))) for l, a in v] for k, v in routes.items()}


def matches(v):
    title = norm(v["title"] + " " + v.get("descr", ""))
    body = norm(v["abstract"] + " " + v["comment"])
    gh = v["source"] == "GitHub"
    if gh:
        body = body[:42000]
    for problem in target:
        titlehit = target[problem].search(title)
        bodyhit = target[problem].search(body)
        q = v["queries"]
        prefix = problem == "abc"
        intended = (
            any(
                a
                in (
                    "dcABC",
                    "dcExtraA",
                    "livezeABC",
                    "ax2",
                    "ax4",
                    "ax6",
                    "ax10",
                    "ax14",
                    "ax20",
                    "ax22",
                    "ghex1",
                    "ghex4",
                    "ghex5",
                    "ghex14",
                    "ghex15",
                )
                or a.startswith(("ghabc", "ghA"))
                for a in q
            )
            if prefix
            else any(
                a
                not in (
                    "dcABC",
                    "dcExtraA",
                    "livezeABC",
                    "ax2",
                    "ax4",
                    "ax6",
                    "ax10",
                    "ax14",
                    "ax20",
                    "ax22",
                    "ghex1",
                    "ghex4",
                    "ghex5",
                    "ghex14",
                    "ghex15",
                )
                and not a.startswith(("ghabc", "ghA"))
                for a in q
            )
        )
        if not (titlehit or bodyhit or intended):
            continue
        pos = title + " " + body
        neighbors = [
            pos[max(0, h.start() - 90) : h.end() + 100] for h in itertools.islice(strict[problem].finditer(pos), 30)
        ]
        if not neighbors:
            neighbors = [
                pos[max(0, h.start() - 60) : h.end() + 65] for h in itertools.islice(target[problem].finditer(pos), 20)
            ]
        found = bool(titlehit or bodyhit)
        nearclaim = next((x for x in neighbors if aim.search(x)), None)
        risk = any(red.search(x) for x in neighbors)
        std = bool(strict[problem].search(pos))
        strong = bool(titlehit and strict[problem].search(title))
        primary = strong and bool(direct.search(title) or red.search(title))
        unrelated = not found or (
            bad.search(pos[:360])
            and not bool(re.search(r"riem+an|number theory|conject|teichmull|zeta|prime number|szpiro", pos))
        )
        signaling = notice.search(title + " " + norm(v["comment"]) + " " + body[:660]) or next(
            (x for x in neighbors if notice.search(x)), None
        )
        conditional = any(constraint.search(x) for x in neighbors)
        # Topic flags. No theorem status is deduced from wording.
        if unrelated:
            signal = "excluded"
        elif v.get("withd"):
            signal = "withdrawn"
        elif signaling:
            signal = "notice"
        elif risk:
            signal = "against?"
        elif primary:
            signal = "head"
        elif nearclaim and conditional:
            signal = "conditional?"
        elif nearclaim and std:
            signal = "near"
        elif strong:
            signal = "topic"
        elif nearclaim:
            signal = "near-other"
        else:
            signal = "related"
        if unrelated:
            way = []
        else:
            way = []
            for window in (title, " ".join(neighbors[:5]), body[:5000]):
                score = [
                    (m.start(), label)
                    for label, reg in routes[problem]
                    if (m := reg.search(window)) and label not in way
                ]
                way.extend([t[1] for t in sorted(score)])
                if len(way) >= 2:
                    break
            if len(way) == 0:
                way = ["Zuordnung offen" if std else "Bezug zu prüfen"]
        yield dict(
            id=v["id"],
            p=problem,
            s=signal,
            r=way[:2],
            w=bool(v.get("withd")),
            k=bool(primary),
            nc=nearclaim or (neighbors[0] if neighbors else ""),
            rsk=risk,
            mod=conditional,
            match=(titlehit.group(0) if titlehit else bodyhit.group(0) if bodyhit else "")[:46],
        )


if __name__ == "__main__":
    # UTF-8 JSON Lines on stdin. The reading index itself contains no abstracts.
    # Each input object supplies id, source, title, abstract, queries (a list),
    # and optionally descr, comment and withd (bool, explicit arXiv notice).
    # Run locally on the public data you obtained. Exclude private evidence excerpts.
    for line in sys.stdin.buffer:
        if not line.strip():
            continue
        x = json.loads(line)
        x.setdefault("comment", "")
        x.setdefault("abstract", "")
        x.setdefault("queries", [])
        for r in matches(x):
            r.pop("nc", None)
            print(json.dumps(r, ensure_ascii=False))
