import java.io.FileWriter;  //Imports
import java.io.PrintWriter;
import java.util.*;


public class HopfieldImagePrototype {

    private static final int ROWS = 10; //Se crea la matríz 10x10
    private static final int COLS = 10;
    private static final int N = ROWS * COLS;

    
    private static final Set<Integer> REFERENCE = new HashSet<>( //Punto de referencia inalterable (dos píxeles activos)
            Arrays.asList(idx(8, 1), idx(9, 1))
    );

    public static void main(String[] args) throws Exception {
        
        int[] ring = makeTargetRing(); //Creación de patrones de entrenamiento
        int[] shiftedRing = makeShiftedRing(1.0, 0.0);
        int[] square = makeSquare();

        List<int[]> patterns = Arrays.asList(ring, shiftedRing, square);

        
        int[] noisyInput = corrupt(ring, 14, 20260520L); //Creación de entrada ruidosa

        
        HopfieldNetwork hebb = HopfieldNetwork.trainHebb(patterns); //Entrenamiento
        HopfieldNetwork pseudo = HopfieldNetwork.trainPseudoinverse(patterns);

        try (PrintWriter out = new PrintWriter(new FileWriter("hopfield_output.txt"))) { //Creación de archivo de salida
            out.println("=== PROTOTIPO HOPFIELD 10x10 ===");
            out.println("Patrones almacenados: aro objetivo, aro desplazado y cuadrado.");
            out.println();

            out.println("PATRON OBJETIVO (ARO):");
            render(ring, out);
            out.println();

            out.println("ENTRADA RUIDOSA:");
            render(noisyInput, out);
            out.println();

            runExperiment("HEBB", hebb, noisyInput, out); //Ejecución de los experimentos

            out.println();
            runExperiment("MATRIZ PSEUDOINVERSA", pseudo, noisyInput, out);
        }

        System.out.println("Listo. Se generó el archivo: hopfield_output.txt");
    }

    private static void runExperiment(String label, HopfieldNetwork net, int[] input, PrintWriter out) {
        out.println("========================================"); //Método que ejecuta un experimento de recuperación de memoria con la red
        out.println("METODO: " + label);
        out.println("========================================");

        int[] current = Arrays.copyOf(input, input.length); //Copia del estado inicial

        out.println("Iteracion 0 (entrada): energia = " + String.format(Locale.US, "%.4f", net.energy(current))); //Mostramos la energía inicial
        render(current, out); //Mostramos el estado inicial
        out.println();

        for (int iter = 1; iter <= 20; iter++) {
            int[] next = net.asynchronousSweep(current);
            out.println("Iteracion " + iter + ": energia = " + String.format(Locale.US, "%.4f", net.energy(next)));
            render(next, out);
            out.println();

            if (Arrays.equals(current, next)) { //Verificamos la convergencia
                out.println("Convergencia alcanzada en la iteracion " + iter + ".");
                current = next;
                break;
            }
            current = next;
        }

        double[] center = estimateCenter(current);
        out.println("Centro estimado (sin contar el punto de referencia):");
        out.println("X = " + String.format(Locale.US, "%.2f", center[0]) +
                    "   Y = " + String.format(Locale.US, "%.2f", center[1]));
        out.println();
    }

 
    //Patrones de ejemplo
    private static int[] makeTargetRing() { //Generación de patrones
        int[][] grid = emptyGrid();
        drawRing(grid, 4.5, 4.5, 3.0, 0.55);
        markReference(grid);
        return flatten(grid);
    }

    private static int[] makeShiftedRing(double dx, double dy) {
        int[][] grid = emptyGrid();
        drawRing(grid, 4.5 + dx, 4.5 + dy, 3.0, 0.55);
        markReference(grid);
        return flatten(grid);
    }

    private static int[] makeSquare() { //Creación de cuadrado 4x4
        int[][] grid = emptyGrid();

        
        for (int r = 3; r <= 6; r++) {
            for (int c = 3; c <= 6; c++) {
                grid[r][c] = 1;
            }
        }

        markReference(grid);
        return flatten(grid);
    }

    private static void drawRing(int[][] grid, double cx, double cy, double radius, double tol) {
        for (int r = 0; r < ROWS; r++) { //Dibujamos un aro en la matriz
            for (int c = 0; c < COLS; c++) {
                double d = Math.hypot(c - cx, r - cy);
                if (Math.abs(d - radius) <= tol) { //Condición
                    grid[r][c] = 1;
                }
            }
        }
    }

    private static void markReference(int[][] grid) { //Activamos los píxeles del conjunto reference
        for (int ref : REFERENCE) {
            int r = ref / COLS;
            int c = ref % COLS;
            grid[r][c] = 1;
        }
    }

    private static int[][] emptyGrid() { //Creación de matriz 10x10 llena de -1
        int[][] grid = new int[ROWS][COLS];
        for (int r = 0; r < ROWS; r++) {
            Arrays.fill(grid[r], -1);
        }
        return grid;
    }

    private static int[] flatten(int[][] grid) { //Convertimos la matriz 10x10 en un vector de 100 posiciones
        int[] v = new int[N];
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLS; c++) {
                v[idx(r, c)] = grid[r][c];
            }
        }
        return v;
    }

    
    //Ruido, perturbación
    private static int[] corrupt(int[] pattern, int flips, long seed) { //Tomamos un patrón y le cambiamos algunos píxeles al azar
        int[] noisy = Arrays.copyOf(pattern, pattern.length);

        List<Integer> candidates = new ArrayList<>();
        for (int i = 0; i < pattern.length; i++) {
            if (!REFERENCE.contains(i)) {
                candidates.add(i);
            }
        }

        Collections.shuffle(candidates, new Random(seed));
        int n = Math.min(flips, candidates.size());

        for (int k = 0; k < n; k++) {
            int i = candidates.get(k);
            noisy[i] *= -1; // flip
        }

        return noisy;
    }

    
    //Visualización
    private static void render(int[] state, PrintWriter out) { //Imprimimos el estado como texto en una grilla 10x10
        for (int r = 0; r < ROWS; r++) {
            out.printf(Locale.US, "%02d | ", r);
            for (int c = 0; c < COLS; c++) {
                int i = idx(r, c);
                char ch;
                if (REFERENCE.contains(i) && state[i] == 1) {
                    ch = 'R'; // punto de referencia
                } else if (state[i] == 1) {
                    ch = 'X'; // píxel activo
                } else {
                    ch = '.'; // píxel inactivo
                }
                out.print(ch);
            }
            out.println();
        }
    }

    //Estimación del centro
    private static double[] estimateCenter(int[] state) { //Calculamos el centro promedio de los píxeles activos
        double sumX = 0.0;
        double sumY = 0.0;
        int count = 0;

        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLS; c++) {
                int i = idx(r, c);
                if (state[i] == 1 && !REFERENCE.contains(i)) {
                    sumX += c;
                    sumY += r;
                    count++;
                }
            }
        }

        if (count == 0) {
            return new double[]{Double.NaN, Double.NaN};
        }

        return new double[]{sumX / count, sumY / count};
    }

    private static int idx(int r, int c) {
        return r * COLS + c;
    }

    
    //Red de Hopfield
    static class HopfieldNetwork {
        private final int size;
        private final double[][] w;

        private HopfieldNetwork(double[][] w) {
            this.size = w.length;
            this.w = w;
        }
        //Entrenamiento con Hebb
        static HopfieldNetwork trainHebb(List<int[]> patterns) {
            int n = patterns.get(0).length;
            double[][] w = new double[n][n];

            for (int[] p : patterns) {
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < n; j++) {
                        if (i != j) {
                            w[i][j] += (p[i] * p[j]) / (double) n;
                        }
                    }
                }
            }

            return new HopfieldNetwork(w);
        }
        //Entrenamiento con Pseudoinversa
        static HopfieldNetwork trainPseudoinverse(List<int[]> patterns) {
            int m = patterns.size();
            int n = patterns.get(0).length;

            // P: n x m
            double[][] P = new double[n][m];
            for (int k = 0; k < m; k++) {
                int[] p = patterns.get(k);
                for (int i = 0; i < n; i++) {
                    P[i][k] = p[i];
                }
            }

            // G = P^T P   (m x m)
            double[][] G = new double[m][m];
            for (int a = 0; a < m; a++) {
                for (int b = 0; b < m; b++) {
                    double sum = 0.0;
                    for (int i = 0; i < n; i++) {
                        sum += P[i][a] * P[i][b];
                    }
                    G[a][b] = sum;
                }
            }

            double[][] Ginv = invert(G);

            // W = P * Ginv * P^T
            double[][] w = new double[n][n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    double sum = 0.0;
                    for (int a = 0; a < m; a++) {
                        for (int b = 0; b < m; b++) {
                            sum += P[i][a] * Ginv[a][b] * P[j][b];
                        }
                    }
                    if (i != j) {
                        w[i][j] = sum;
                    }
                }
            }

            //Simetrización numérica y diagonal nula
            for (int i = 0; i < n; i++) {
                w[i][i] = 0.0;
                for (int j = i + 1; j < n; j++) {
                    double v = 0.5 * (w[i][j] + w[j][i]);
                    w[i][j] = v;
                    w[j][i] = v;
                }
            }

            return new HopfieldNetwork(w);
        }

        int[] asynchronousSweep(int[] state) {
            int[] s = Arrays.copyOf(state, state.length);

            for (int i = 0; i < size; i++) {
                double sum = 0.0;
                for (int j = 0; j < size; j++) {
                    sum += w[i][j] * s[j];
                }

                if (sum > 0) {
                    s[i] = 1;
                } else if (sum < 0) {
                    s[i] = -1;
                }
                //Si sum == 0, se conserva el valor anterior
            }

            return s;
        }

        double energy(int[] state) {
            double e = 0.0;
            for (int i = 0; i < size; i++) {
                for (int j = 0; j < size; j++) {
                    e += w[i][j] * state[i] * state[j];
                }
            }
            return -0.5 * e;
        }

        private static double[][] invert(double[][] a) {
            int n = a.length;
            double[][] aug = new double[n][2 * n];

            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    aug[i][j] = a[i][j];
                }
                aug[i][n + i] = 1.0;
            }

            for (int col = 0; col < n; col++) {
                int pivot = col;
                for (int r = col + 1; r < n; r++) {
                    if (Math.abs(aug[r][col]) > Math.abs(aug[pivot][col])) {
                        pivot = r;
                    }
                }

                if (Math.abs(aug[pivot][col]) < 1e-12) {
                    throw new IllegalStateException("Matriz singular o casi singular en la pseudoinversa.");
                }

                if (pivot != col) {
                    double[] tmp = aug[col];
                    aug[col] = aug[pivot];
                    aug[pivot] = tmp;
                }

                double div = aug[col][col];
                for (int j = 0; j < 2 * n; j++) {
                    aug[col][j] /= div;
                }

                for (int r = 0; r < n; r++) {
                    if (r == col) continue;
                    double factor = aug[r][col];
                    for (int j = 0; j < 2 * n; j++) {
                        aug[r][j] -= factor * aug[col][j];
                    }
                }
            }

            double[][] inv = new double[n][n];
            for (int i = 0; i < n; i++) {
                System.arraycopy(aug[i], n, inv[i], 0, n);
            }
            return inv;
        }
    }
}