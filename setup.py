from setuptools import setup, find_packages

setup(
    name="equilearn",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "flask>=3.0.0",
        "scikit-learn>=1.4.0",
        "pandas>=2.1.0",
        "numpy>=1.26.0",
        "joblib>=1.3.0",
        "pyyaml>=6.0.1",
        "loguru>=0.7.2",
    ],
    extras_require={
        "flock": ["flock-sdk>=0.1.0"],
        "dev": ["pytest", "black", "ruff"],
    },
    entry_points={
        "console_scripts": [
            "equilearn-data=scripts.generate_data:main",
            "equilearn-train=scripts.run_federation:main",
            "equilearn-dashboard=scripts.run_dashboard:main",
        ]
    },
)
