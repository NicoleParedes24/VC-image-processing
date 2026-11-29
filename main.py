from ejercicios.ejercicio1 import ejercicio1
from ejercicios.ejercicio2 import ejercicio2
from ejercicios.ejercicio3 import ejercicio3
from ejercicios.ejercicio4 import ejercicio4


def main():
    print("=== Reto 1: Conversion a escala de grises ===")
    ejercicio1()
    input("\nPresiona Enter para continuar con el Reto 2...")

    print("\n=== Reto 2: Ajuste de contraste ===")
    ejercicio2()
    input("\nPresiona Enter para continuar con el Reto 3...")

    print("\n=== Reto 3: Ecualizacion ===")
    ejercicio3()
    input("\nPresiona Enter para continuar con el Reto 4...")

    print("\n=== Reto 4: Binarizacion ===")
    ejercicio4()


if __name__ == "__main__":
    main()
