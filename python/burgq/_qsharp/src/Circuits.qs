namespace BurgQ.Circuits {
    import Std.Intrinsic.*;
    import Std.Measurement.*;
    import Std.Diagnostics.*;
    import BurgQ.Operations.*;
    import BurgQ.Measurements.*;

    /// Prepare a maximally entangled Bell pair (|00> + |11>) / sqrt(2) and measure in Z basis.
    operation PrepareBellState() : (Result, Result) {
        use qs = Qubit[2];
        H(qs[0]);
        CNOT(qs[0], qs[1]);
        let r0 = MResetZ(qs[0]);
        let r1 = MResetZ(qs[1]);
        return (r0, r1);
    }

    /// Prepare an n-qubit GHZ state (|0...0> + |1...1>) / sqrt(2) and measure in Z basis.
    operation PrepareGHZState(n : Int) : Result[] {
        if n < 1 {
            fail $"PrepareGHZState requires n >= 1, got {n}";
        }
        use qs = Qubit[n];
        H(qs[0]);
        for i in 0..n - 2 {
            CNOT(qs[i], qs[i + 1]);
        }
        let res = MeasureInPauliBasis([3, size = n], qs);
        return res;
    }

    /// Parameterized variational circuit matching BURG Q's `variational` template.
    operation RunVariationalLayer(
        nQubits : Int,
        features : Double[],
        weights : Double[],
        nLayers : Int,
        entangler : Int,
        pauliCodes : Int[]
    ) : Result[] {
        if nQubits < 1 {
            fail $"RunVariationalLayer requires nQubits >= 1, got {nQubits}";
        }
        if nLayers < 0 {
            fail $"RunVariationalLayer requires nLayers >= 0, got {nLayers}";
        }
        let neededWeights = nLayers * 2 * nQubits;
        if Length(weights) < neededWeights {
            fail $"RunVariationalLayer requires at least {neededWeights} weights, got {Length(weights)}";
        }
        use qs = Qubit[nQubits];
        EncodeAngleRy(features, qs);
        mutable wIdx = 0;
        for _ in 0..nLayers - 1 {
            for q in 0..nQubits - 1 {
                Ry(weights[wIdx], qs[q]);
                set wIdx += 1;
                Rz(weights[wIdx], qs[q]);
                set wIdx += 1;
            }
            if entangler == 1 {
                EntangleLinearCNOT(qs);
            } elif entangler == 2 {
                EntangleRingCNOT(qs);
            } elif entangler == 3 {
                EntangleFullCZ(qs);
            }
        }
        return MeasureInPauliBasis(pauliCodes, qs);
    }

    /// Strongly entangling layer with Rz-Ry-Rz rotations and shifting CNOT connectivity.
    operation RunStronglyEntangling(
        nQubits : Int,
        features : Double[],
        weights : Double[],
        nLayers : Int,
        pauliCodes : Int[]
    ) : Result[] {
        if nQubits < 1 {
            fail $"RunStronglyEntangling requires nQubits >= 1, got {nQubits}";
        }
        if nLayers < 0 {
            fail $"RunStronglyEntangling requires nLayers >= 0, got {nLayers}";
        }
        let neededWeights = nLayers * 3 * nQubits;
        if Length(weights) < neededWeights {
            fail $"RunStronglyEntangling requires at least {neededWeights} weights, got {Length(weights)}";
        }
        use qs = Qubit[nQubits];
        EncodeAngleRy(features, qs);
        mutable wIdx = 0;
        for l in 0..nLayers - 1 {
            for q in 0..nQubits - 1 {
                Rz(weights[wIdx], qs[q]);
                set wIdx += 1;
                Ry(weights[wIdx], qs[q]);
                set wIdx += 1;
                Rz(weights[wIdx], qs[q]);
                set wIdx += 1;
            }
            if nQubits > 1 {
                let step = (l % (nQubits - 1)) + 1;
                for q in 0..nQubits - 1 {
                    let target = (q + step) % nQubits;
                    if target != q {
                        CNOT(qs[q], qs[target]);
                    }
                }
            }
        }
        return MeasureInPauliBasis(pauliCodes, qs);
    }

    /// Data-reuploading circuit interleaving feature encoding and trainable rotations.
    operation RunDataReuploading(
        nQubits : Int,
        features : Double[],
        weights : Double[],
        nLayers : Int,
        pauliCodes : Int[]
    ) : Result[] {
        if nQubits < 1 {
            fail $"RunDataReuploading requires nQubits >= 1, got {nQubits}";
        }
        if nLayers < 0 {
            fail $"RunDataReuploading requires nLayers >= 0, got {nLayers}";
        }
        let neededWeights = nLayers * 2 * nQubits;
        if Length(weights) < neededWeights {
            fail $"RunDataReuploading requires at least {neededWeights} weights, got {Length(weights)}";
        }
        use qs = Qubit[nQubits];
        mutable wIdx = 0;
        for _ in 0..nLayers - 1 {
            for q in 0..nQubits - 1 {
                if q < Length(features) {
                    Ry(features[q], qs[q]);
                }
                Ry(weights[wIdx], qs[q]);
                set wIdx += 1;
                Rz(weights[wIdx], qs[q]);
                set wIdx += 1;
            }
            EntangleLinearCNOT(qs);
        }
        return MeasureInPauliBasis(pauliCodes, qs);
    }

    /// Experimental quantum attention similarity feature map using CRy interactions.
    operation RunQuantumAttentionPair(
        nQubits : Int,
        query : Double[],
        key : Double[],
        weights : Double[],
        pauliCodes : Int[]
    ) : Result[] {
        use qs = Qubit[nQubits];
        for q in 0..nQubits - 1 {
            H(qs[q]);
            if q < Length(query) {
                Ry(query[q], qs[q]);
            }
            if q < Length(key) {
                Rz(key[q], qs[q]);
            }
        }
        mutable wIdx = 0;
        for q in 0..nQubits - 1 {
            if wIdx < Length(weights) {
                Rx(weights[wIdx], qs[q]);
                set wIdx += 1;
            }
        }
        for q in 0..nQubits - 2 {
            if wIdx < Length(weights) {
                ApplyCRY(weights[wIdx], qs[q], qs[q + 1]);
                set wIdx += 1;
            }
        }
        if nQubits > 2 {
            CZ(qs[nQubits - 1], qs[0]);
        }
        return MeasureInPauliBasis(pauliCodes, qs);
    }

    /// Generic BURG Q gate tape executor for shot-based Q# simulation of any compiled CircuitSpec.
    operation ExecuteGateTape(
        nQubits : Int,
        gateCodes : Int[],
        q0s : Int[],
        q1s : Int[],
        angles : Double[],
        pauliCodes : Int[]
    ) : Result[] {
        if nQubits < 1 {
            fail $"ExecuteGateTape requires nQubits >= 1, got {nQubits}";
        }
        let count = Length(gateCodes);
        if Length(q0s) != count or Length(q1s) != count or Length(angles) != count {
            fail $"ExecuteGateTape array length mismatch: gateCodes={count}, q0s={Length(q0s)}, q1s={Length(q1s)}, angles={Length(angles)}";
        }
        use qs = Qubit[nQubits];
        for i in 0..count - 1 {
            ApplyGateCode(gateCodes[i], q0s[i], q1s[i], angles[i], qs);
        }
        return MeasureInPauliBasis(pauliCodes, qs);
    }

    /// Dual-input recurrent quantum memory cell matching BURG Q's `quantum_memory_cell` template.
    operation RunQuantumMemoryCell(
        nQubits : Int,
        summary : Double[],
        prevState : Double[],
        weights : Double[],
        nLayers : Int,
        pauliCodes : Int[]
    ) : Result[] {
        use qs = Qubit[nQubits];
        for q in 0..nQubits - 1 {
            if q < Length(summary) {
                Ry(summary[q], qs[q]);
            }
            if q < Length(prevState) {
                Rz(prevState[q], qs[q]);
            }
        }
        mutable wIdx = 0;
        for _ in 0..nLayers - 1 {
            for q in 0..nQubits - 1 {
                if wIdx < Length(weights) {
                    Ry(weights[wIdx], qs[q]);
                    set wIdx += 1;
                }
                if wIdx < Length(weights) {
                    Rz(weights[wIdx], qs[q]);
                    set wIdx += 1;
                }
            }
            if nQubits > 1 {
                for q in 0..nQubits - 1 {
                    if wIdx < Length(weights) {
                        ApplyCRY(weights[wIdx], qs[q], qs[(q + 1) % nQubits]);
                        set wIdx += 1;
                    }
                }
            }
        }
        return MeasureInPauliBasis(pauliCodes, qs);
    }

    /// Apply a BURG Q gate tape directly to caller-allocated qubits without releasing them.
    /// Used for top-level DumpMachine() exact statevector extraction.
    operation ApplyGateTape(
        gateCodes : Int[],
        q0s : Int[],
        q1s : Int[],
        angles : Double[],
        qs : Qubit[]
    ) : Unit {
        let count = Length(gateCodes);
        if Length(q0s) != count or Length(q1s) != count or Length(angles) != count {
            fail $"ApplyGateTape array length mismatch: gateCodes={count}, q0s={Length(q0s)}, q1s={Length(q1s)}, angles={Length(angles)}";
        }
        for i in 0..count - 1 {
            ApplyGateCode(gateCodes[i], q0s[i], q1s[i], angles[i], qs);
        }
    }

    /// Generic BURG Q gate tape executor that calls DumpMachine() for exact statevector extraction.
    operation ExecuteGateTapeDump(
        nQubits : Int,
        gateCodes : Int[],
        q0s : Int[],
        q1s : Int[],
        angles : Double[]
    ) : Unit {
        if nQubits < 1 {
            fail $"ExecuteGateTapeDump requires nQubits >= 1, got {nQubits}";
        }
        let count = Length(gateCodes);
        if Length(q0s) != count or Length(q1s) != count or Length(angles) != count {
            fail $"ExecuteGateTapeDump array length mismatch: gateCodes={count}, q0s={Length(q0s)}, q1s={Length(q1s)}, angles={Length(angles)}";
        }
        use qs = Qubit[nQubits];
        for i in 0..count - 1 {
            ApplyGateCode(gateCodes[i], q0s[i], q1s[i], angles[i], qs);
        }
        DumpMachine();
        ResetAll(qs);
    }
}
