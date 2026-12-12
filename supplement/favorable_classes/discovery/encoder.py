"""Executable 22-read, 8-bit encoder. Each indexed sensor returns a Q10 integer."""
from fractions import Fraction as F
import json, hashlib
from pathlib import Path
from verify import require, verify
from discover import ThermalGrid, D

HERE = Path(__file__).resolve().parent
SCALE = 1024


class CompiledSensor:
    def __init__(self, witness):
        cert = verify(witness)
        self.K = 1 << witness['bits']
        grid = ThermalGrid(witness['side'])
        v = {(i,j):int(k) for i,j,k in witness['visits']}
        self.sites = list(map(tuple,witness['load_sites']))
        self.weights = [v[site]*grid.row(site)[0] for site in self.sites]
        self.denominator = D*int(witness['denominator'])
        self.total = sum(self.weights)
        # Every sensor differs from the actual normalized physical input by at
        # most half a Q10 grid cell. The bin midpoint is decoded exactly here.
        self.error_bound = (F(cert['true_worst_error_at_most']) +
                            F(self.total,2*SCALE*self.denominator))
        require(self.error_bound <= F(witness['epsilon']), 'Q10 error exceeds tolerance')

    def encode(self, read):
        value = 0
        for site,weight in zip(self.sites,self.weights):
            code = read(site)
            require(type(code) is int and -SCALE <= code <= SCALE, "Invalid Q10 sensor code")
            value += weight*code
        mass = self.total*SCALE
        return min(self.K-1, (self.K*(value+mass))//(2*mass))

    def decode(self, label):
        if type(label) is not int or not 0<=label<self.K:
            raise ValueError('outside label alphabet')
        return F((2*label+1-self.K)*self.total,self.K*self.denominator)


def main():
    sensor = CompiledSensor(json.loads((HERE/'witness.json').read_text()))
    checked = 0
    for seed in range(100):
        reads = {}
        def get(site):
            assert site not in reads
            v=hashlib.sha256(f'{seed}:{site}'.encode()).digest()
            reads[site]=int.from_bytes(v[:4],'big')%(2*SCALE+1)-SCALE
            return reads[site]
        label = sensor.encode(get)
        assert len(reads)==len(sensor.sites)==22
        z=F(sum(w*reads[i] for i,w in zip(sensor.sites,sensor.weights)),
            SCALE*sensor.denominator)
        assert abs(sensor.decode(label)-z)<=F(sensor.total,sensor.K*sensor.denominator)
        checked+=1
    # Include saturation on both chamber boundaries.
    for sign in (-1,1):
        label=sensor.encode(lambda _: sign*SCALE)
        assert label==(sensor.K-1 if sign==1 else 0)
    result=dict(queries=22,label_bits=8,sensor_Q10_max_error='1/2048',
                bounded_error_including_Q10=str(sensor.error_bound),
                bound_decimal=float(sensor.error_bound),test_vectors=checked+2)
    (HERE/'encoder_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    main()
