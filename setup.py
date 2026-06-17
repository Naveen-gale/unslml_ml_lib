from setuptools import setup, find_packages

setup(
    name="unslml",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "pandas>=1.3.0",
        "numpy>=1.20.0",
        "scikit-learn>=1.0.0"
    ],
    author="Galen",
    description="AutoML and Machine Learning Library",
    python_requires=">=3.8",
)

