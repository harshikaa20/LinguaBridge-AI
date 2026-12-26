
import argostranslate.package

print("Checking Argos language packages...")

argostranslate.package.update_package_index()

packages = argostranslate.package.get_available_packages()

required_pairs = [
    ("en", "ta", "English to Tamil"),
    ("ta", "en", "Tamil to English"),
    ("en", "hi", "English to Hindi"),
    ("hi", "en", "Hindi to English"),
]

for source, target, name in required_pairs:
    available = any(
        package.from_code == source and package.to_code == target
        for package in packages
    )

    status = "AVAILABLE" if available else "NOT AVAILABLE"
    print(f"{name}: {status}")
