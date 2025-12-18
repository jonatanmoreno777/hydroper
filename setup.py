# -*- coding: utf-8 -*-
#!/usr/bin/env python
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="hydroper",
    version="1.0.0",
    author="Elmer Jonatan Moreno-Villafuerte",
    author_email="elmermorenovillafuerte@gmail.com",
    description="Python library for hydrological analysis of ANDREA database (ANA Peru)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/jonatanmoreno777/hydroper",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Hydrology",
        "Intended Audience :: Science/Research",
        "Development Status :: 4 - Beta",
    ],
    python_requires=">=3.7",
    install_requires=[
        "pandas>=1.3.0",
        "numpy>=1.21.0",
        "requests>=2.26.0",
        "scikit-learn>=1.0.0",
        "plotly>=5.3.0",
        "tqdm>=4.62.0",
    ],
    extras_require={
        "full": [
            "folium>=0.12.0",
            "geopandas>=0.10.0",
            "holoviews>=1.14.0",
            "bokeh>=2.4.0",
        ],
        "test": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ],
        "docs": [
            "sphinx>=5.0.0",
            "sphinx-rtd-theme>=1.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "hydroper=hydroper.cli:main",
        ],
    },
    include_package_data=True,
    keywords="hydrology, peru, andrea, ana, precipitation, flow, water",
)