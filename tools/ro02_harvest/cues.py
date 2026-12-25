"""Balanced offline cue manifest. No target slots or pair ordering in the prompts."""
import json


def prompt(country, city, cue):
    if cue not in ("capital", "association"):
        raise ValueError(cue)
    relation = "the capital of" if cue == "capital" else "associated with"
    return f"Is {city} {relation} {country}? Answer yes or no.\nAnswer:"


def wrong_countries(groups):
    countries = sorted(g[0] for g in groups if g[3] != "-")
    if len(countries) < 2 or len(set(countries)) != len(countries):
        raise ValueError("need distinct countries")
    return dict(zip(countries, countries[1:] + countries[:1], strict=True))


def manifest(training, evaluation):
    prompts = []
    for groups in (training, evaluation):
        wrong = wrong_countries(groups)
        for country, capital, _, other in groups:
            if other == "-":
                continue
            for city in sorted((capital, other)):
                prompts.extend([prompt(country, city, "capital"),
                                prompt(country, city, "association"),
                                prompt(wrong[country], city, "capital")])
    if len(set(prompts)) != len(prompts):
        raise ValueError("duplicated prompt")
    return sorted(prompts)


if __name__ == "__main__":
    from experiments.transfer import load
    print(json.dumps(manifest(load("relations")[1], load("relations-fresh")[1])))
