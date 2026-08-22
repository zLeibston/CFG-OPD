import subprocess
from pathlib import Path


def test_aig_setup_script_is_safe_and_syntax_valid():
    script = Path("scripts/setup_aig_verl.sh")
    contents = script.read_text(encoding="utf-8")
    assert "conda activate aig" in contents
    assert "--no-deps -e" in contents
    assert "flash_attn_2_cuda" in contents
    assert "pip install -r requirements.txt" not in contents
    assert "pytest tests -q" in contents
    result = subprocess.run(["bash", "-n", str(script)], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
