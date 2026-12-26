from verificar import final_answer, is_spanish, math_equal, ngram_overlap, run_tests


def test_math_equal():
    assert math_equal(r"La respuesta es \boxed{\frac{1}{2}}", "0.5")
    assert not math_equal(r"\boxed{2\pi}", "6.2832")                  # sin tolerancia no hay aproximaciones
    assert math_equal(r"\boxed{6.2832}", "2*pi", tol=1e-4)
    assert math_equal(r"\boxed{(0, 2)}", "(0, 2)") and not math_equal(r"\boxed{(2, 0)}", "(0, 2)")
    assert math_equal(r"\boxed{\{5, 2\}}", "{2, 5}")
    assert math_equal(r"\boxed{\frac{16\pi}{3}\left(1-\frac{\sqrt{2}}{2}\right)}", "16*pi/3*(1 - sqrt(2)/2)")
    assert not math_equal("no sé", "3")


def test_final_answer_takes_last_boxed():
    assert final_answer(r"primero \boxed{1} y al final \boxed{x^2}") == "x^2"


ADD_CPP = "#include <iostream>\nint main(){long long a,b;std::cin>>a>>b;std::cout<<a+b<<'\\n';}"
LOOP_PY = "while True:\n    pass\n"
TESTS = [{"input": "2 3\n", "output": "5"}, {"input": "-1 1\n", "output": "0"}]


def test_run_tests_cpp_and_python():
    assert run_tests(ADD_CPP, "cpp", TESTS)
    assert run_tests("a, b = map(int, input().split())\nprint(a + b)", "python", TESTS)
    assert not run_tests("print(0)", "python", TESTS)
    assert not run_tests(LOOP_PY, "python", TESTS, timeout_s=1)
    assert not run_tests("int main( {", "cpp", TESTS)


def test_rejects_english_reasoning():
    assert is_spanish("Primero calculo la derivada de la función y después evalúo en el punto que nos piden.")
    assert not is_spanish("First I compute the derivative of the function and then evaluate it at the point.")
    mixed = ("Primero calculo la derivada. " + "Then we take the limit as it goes to the point and the value is the answer. " * 3)
    assert not is_spanish(mixed)


def test_overlap_filter():
    q = "Encuentra los valores propios de la matriz A = [[4, 1], [2, 3]] y explica"
    assert ngram_overlap(q, q) == 1.0
    assert ngram_overlap(q, "Calcula la integral de x al cuadrado entre cero y uno por favor") == 0.0


def test_run_tests_in_sandbox_has_no_network():
    import shutil

    import pytest
    if not shutil.which("podman"):
        pytest.skip("sin podman")
    assert run_tests(ADD_CPP, "cpp", TESTS, sandbox=True)
    net = "import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=2)\nprint(5)"
    assert not run_tests(net, "python", TESTS[:1], sandbox=True)
