"""imagen it - SSVEP decoder benchmark.

Typical use::

    from imagen_it.config import Config
    from imagen_it.benchmark import run_all
    from imagen_it.recommend import recommend

    cfg = Config(datasets=["SYNTHETIC"])
    results = run_all(cfg)
    print(recommend(results, cfg).summary())
"""
