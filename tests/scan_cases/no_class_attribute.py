
class Tool:
    polydiv = staticmethod(lambda a, b: (a, b))
    def run(self):
        return self.polydiv(1, 2)
Tool.polydiv(1, 2)
